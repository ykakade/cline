import {
	AgentSideConnection,
	type Client,
	ClientSideConnection,
	type ContentBlock,
	ndJsonStream,
	PROTOCOL_VERSION,
} from "@agentclientprotocol/sdk";
import type { CoreSessionEvent } from "@cline/core";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const { createCliCore } = vi.hoisted(() => ({ createCliCore: vi.fn() }));
vi.mock("../session/session", () => ({ createCliCore }));
vi.mock("../runtime/prompt", () => ({
	resolveSystemPrompt: vi.fn().mockResolvedValue("system prompt"),
}));

const { AcpAgent } = await import("./acpAgent");
const { AcpTurn, SESSION_STEERING_METHOD } = await import("./steering");

const SESSION_ID = "session-1";
const PROMPT_REQUIRED = { outcome: "promptRequired", reason: "noRunningTurn" };

type SendInput = { sessionId: string; prompt: string; delivery?: string };
type AgentEventPayload = Extract<
	CoreSessionEvent,
	{ type: "agent_event" }
>["payload"];

/** Stands in for the core session: tests decide when runs start and end. */
class FakeCore {
	private readonly listeners = new Set<(event: CoreSessionEvent) => void>();
	private readonly queue: Array<{ id: string; prompt: string }> = [];
	private endRun?: (result: { finishReason: string }) => void;
	private nextId = 0;

	readonly send = vi.fn(async (input: SendInput) => {
		if (input.delivery) {
			if (input.delivery === "steer") {
				this.queue.push({ id: `p${this.nextId++}`, prompt: input.prompt });
				this.emitQueue();
			}
			return undefined;
		}
		return new Promise((resolve) => {
			this.endRun = resolve;
		});
	});
	readonly abort = vi.fn(async () => {});
	readonly get = vi.fn(async () => ({ status: "running" }));
	readonly start = vi.fn(async () => ({ sessionId: SESSION_ID }));
	readonly dispose = vi.fn(async () => {});
	readonly pendingPrompts = {
		delete: vi.fn(async ({ promptId }: { promptId: string }) => {
			const index = this.queue.findIndex((entry) => entry.id === promptId);
			if (index >= 0) this.queue.splice(index, 1);
			this.emitQueue();
		}),
	};

	subscribe(listener: (event: CoreSessionEvent) => void) {
		this.listeners.add(listener);
		return () => this.listeners.delete(listener);
	}

	emit(event: CoreSessionEvent) {
		for (const listener of this.listeners) listener(event);
	}

	agentEvent(
		event: Record<string, unknown>,
		payload: Partial<AgentEventPayload> = {},
	) {
		this.emit({
			type: "agent_event",
			payload: { sessionId: SESSION_ID, event, ...payload },
		} as CoreSessionEvent);
	}

	status(status: string) {
		this.emit({ type: "status", payload: { sessionId: SESSION_ID, status } });
	}

	iterate() {
		this.agentEvent({ type: "iteration_start", iteration: 1 });
	}

	done(reason = "completed", text = "") {
		this.agentEvent({ type: "done", reason, text, iterations: 1 });
	}

	/** Hand the oldest steer to the model, as the runtime does. */
	takeSteer() {
		const entry = this.queue.shift();
		if (!entry) throw new Error("no steer is queued");
		this.emitQueue();
		this.emit({
			type: "pending_prompt_submitted",
			payload: {
				sessionId: SESSION_ID,
				...entry,
				delivery: "steer",
				attachmentCount: 0,
			},
		});
	}

	finishRun(finishReason = "completed") {
		this.endRun?.({ finishReason });
	}

	private emitQueue() {
		this.emit({
			type: "pending_prompts",
			payload: {
				sessionId: SESSION_ID,
				prompts: this.queue.map((entry) => ({
					...entry,
					delivery: "steer" as const,
					attachmentCount: 0,
				})),
			},
		});
	}
}

/** Lets queued microtasks and stream reads finish. */
const flush = () => new Promise((resolve) => setTimeout(resolve, 20));

async function isPending(promise: Promise<unknown>) {
	await flush();
	const pending = Symbol("pending");
	return (await Promise.race([promise, Promise.resolve(pending)])) === pending;
}

describe("ACP session steering", () => {
	let core: FakeCore;
	let client: ClientSideConnection;
	let agent: InstanceType<typeof AcpAgent>;

	beforeEach(() => {
		core = new FakeCore();
		createCliCore.mockReset().mockResolvedValue(core);

		const toAgent = new TransformStream<Uint8Array, Uint8Array>();
		const toClient = new TransformStream<Uint8Array, Uint8Array>();
		new AgentSideConnection(
			(conn) => {
				agent = new AcpAgent(conn);
				return agent;
			},
			ndJsonStream(toClient.writable, toAgent.readable),
		);
		client = new ClientSideConnection(
			() => ({ sessionUpdate: async () => {} }) as unknown as Client,
			ndJsonStream(toAgent.writable, toClient.readable),
		);
		(agent as unknown as { sessions: Map<string, unknown> }).sessions.set(
			SESSION_ID,
			{
				id: SESSION_ID,
				cwd: process.cwd(),
				mcpServers: [],
				currentMode: "act",
				currentProviderId: "anthropic",
				currentModelId: "claude-sonnet",
				autoApproveTools: false,
			},
		);
	});

	afterEach(async () => {
		await agent.shutdown();
	});

	const text = (value: string): ContentBlock[] => [
		{ type: "text", text: value },
	];
	const steer = (prompt: unknown = text("use tabs")) =>
		client.extMethod(SESSION_STEERING_METHOD, {
			sessionId: SESSION_ID,
			prompt,
		});
	const prompt = (value = "do the work") =>
		client.prompt({ sessionId: SESSION_ID, prompt: text(value) });
	/** Starts a turn; wrapped so that awaiting this does not await the turn. */
	const runningTurn = async () => {
		const response = prompt();
		await vi.waitFor(() => expect(core.send).toHaveBeenCalled());
		core.iterate();
		return { response };
	};
	const steersSent = () =>
		core.send.mock.calls
			.map(([input]) => input)
			.filter((input) => input.delivery === "steer");

	it("advertises steering during initialize", async () => {
		const response = await client.initialize({
			protocolVersion: PROTOCOL_VERSION,
		});

		expect(response._meta).toEqual({ steering: { supported: true } });
	});

	it("delivers a steer to the running turn", async () => {
		const { response } = await runningTurn();

		await expect(steer()).resolves.toEqual({ outcome: "injected" });
		expect(steersSent()).toEqual([
			{ sessionId: SESSION_ID, prompt: "use tabs", delivery: "steer" },
		]);

		core.takeSteer();
		core.done();
		core.finishRun();
		await expect(response).resolves.toEqual({ stopReason: "end_turn" });
	});

	it("asks for a prompt when no turn is running", async () => {
		await expect(steer()).resolves.toEqual(PROMPT_REQUIRED);

		const { response } = await runningTurn();
		core.done();
		core.finishRun();
		await response;

		await expect(steer()).resolves.toEqual(PROMPT_REQUIRED);
		expect(steersSent()).toEqual([]);
	});

	it("holds an early steer until the run has started", async () => {
		const response = prompt();
		await vi.waitFor(() => expect(core.send).toHaveBeenCalled());
		const steering = steer();

		expect(await isPending(steering)).toBe(true);
		expect(steersSent()).toEqual([]);

		core.iterate();
		await expect(steering).resolves.toEqual({ outcome: "injected" });
		core.takeSteer();
		core.finishRun();
		await response;
	});

	it("releases an early steer when the turn fails to start", async () => {
		let fail!: (error: Error) => void;
		createCliCore.mockReturnValue(
			new Promise((_, reject) => {
				fail = reject;
			}),
		);
		const response = prompt();
		const failure = expect(response).rejects.toBeDefined();
		const steering = steer();
		await flush();
		fail(new Error("no runtime"));

		await failure;
		await expect(steering).resolves.toEqual(PROMPT_REQUIRED);
	});

	it.each([
		["an image", [{ type: "image", mimeType: "image/png", data: "" }]],
		["mixed content", [...text("look"), { type: "resource_link" }]],
		["empty text", text("  ")],
		["no blocks", []],
		["a malformed block", [null]],
		["a non-array prompt", "use tabs"],
	])("refuses to steer with %s", async (_name, blocks) => {
		const { response } = await runningTurn();

		await expect(steer(blocks)).rejects.toMatchObject({
			code: -32602,
			data: { field: "prompt" },
		});
		expect(steersSent()).toEqual([]);

		core.finishRun();
		await response;
	});

	it("rejects unknown sessions and unknown extension methods", async () => {
		await expect(
			client.extMethod(SESSION_STEERING_METHOD, {
				sessionId: "missing",
				prompt: text("hi"),
			}),
		).rejects.toMatchObject({ code: -32602, data: { field: "sessionId" } });
		await expect(client.extMethod("_session/other", {})).rejects.toMatchObject({
			code: -32601,
		});
	});

	describe("when a steer misses the last model request of a run", () => {
		const lateSteer = async () => {
			const { response } = await runningTurn();
			await steer();
			core.done();
			core.finishRun();
			expect(await isPending(response)).toBe(true);
			core.takeSteer();
			return { response };
		};

		it("keeps the prompt open until the follow-up run ends", async () => {
			const { response } = await lateSteer();
			// Over the hub the finished run reports `done` and idle again after
			// the follow-up run was announced.
			core.done();
			core.status("idle");
			expect(await isPending(response)).toBe(true);

			core.status("running");
			core.iterate();
			expect(await isPending(response)).toBe(true);

			core.status("idle");
			await expect(response).resolves.toEqual({ stopReason: "end_turn" });
		});

		it("accepts another steer during the follow-up run", async () => {
			const { response } = await lateSteer();
			core.iterate();

			await expect(steer(text("and docs"))).resolves.toEqual({
				outcome: "injected",
			});
			core.takeSteer();
			core.status("idle");
			await expect(response).resolves.toEqual({ stopReason: "end_turn" });
		});

		it("reports how the follow-up run stopped", async () => {
			const { response } = await lateSteer();
			core.iterate();
			core.done("max_iterations");
			core.status("idle");

			await expect(response).resolves.toEqual({
				stopReason: "max_turn_requests",
			});
		});

		it("fails the prompt when the follow-up run fails", async () => {
			const { response } = await lateSteer();
			const failure = expect(response).rejects.toMatchObject({
				message: expect.stringContaining("provider is down"),
			});
			core.iterate();
			core.agentEvent({
				type: "error",
				error: new Error("provider is down"),
				recoverable: false,
			});
			core.status("failed");

			await failure;
		});

		it("fails the prompt when the hub only reports a failed result", async () => {
			const { response } = await lateSteer();
			const failure = expect(response).rejects.toMatchObject({
				message: expect.stringContaining("provider is down"),
			});
			core.iterate();
			core.done("error", "provider is down");
			core.status("idle");

			await failure;
		});

		it("aborts a follow-up run cancelled before it started", async () => {
			const { response } = await lateSteer();
			await client.cancel({ sessionId: SESSION_ID });
			await flush();
			expect(core.abort).toHaveBeenCalledTimes(1);

			core.status("running");
			expect(core.abort).toHaveBeenCalledTimes(2);
			core.status("idle");
			await expect(response).resolves.toEqual({ stopReason: "cancelled" });
		});
	});

	it("withdraws undelivered steers on cancel", async () => {
		const { response } = await runningTurn();
		await steer();
		await client.cancel({ sessionId: SESSION_ID });
		await vi.waitFor(() => expect(core.abort).toHaveBeenCalled());

		expect(core.pendingPrompts.delete).toHaveBeenCalledWith({
			sessionId: SESSION_ID,
			promptId: "p0",
		});
		await expect(steer()).resolves.toEqual(PROMPT_REQUIRED);

		core.finishRun("aborted");
		await expect(response).resolves.toEqual({ stopReason: "cancelled" });
	});

	it("withdraws undelivered steers when the run fails", async () => {
		const { response } = await runningTurn();
		await steer();
		core.finishRun("error");

		await response;
		expect(core.pendingPrompts.delete).toHaveBeenCalledTimes(1);
	});

	it("ignores subagents and teammates finishing", async () => {
		const { response } = await runningTurn();
		await steer();
		core.agentEvent({ type: "done", reason: "completed", parentAgentId: "a" });
		core.agentEvent(
			{ type: "done", reason: "completed" },
			{ teamRole: "teammate" },
		);
		// Taken by the main run, so no follow-up run is expected.
		core.takeSteer();
		core.done();
		core.finishRun();

		await expect(response).resolves.toEqual({ stopReason: "end_turn" });
	});

	it("keeps the running turn cancellable and steerable after a second prompt", async () => {
		const { response } = await runningTurn();

		await expect(prompt("next task")).resolves.toEqual({
			stopReason: "end_turn",
		});
		expect(core.send).toHaveBeenLastCalledWith({
			sessionId: SESSION_ID,
			prompt: "next task",
			delivery: "queue",
		});
		await expect(steer()).resolves.toEqual({ outcome: "injected" });

		await client.cancel({ sessionId: SESSION_ID });
		await vi.waitFor(() => expect(core.abort).toHaveBeenCalled());
		core.finishRun("aborted");
		await expect(response).resolves.toEqual({ stopReason: "cancelled" });
	});

	it("does not wait forever when the end of a follow-up run is lost", async () => {
		const turn = new AcpTurn(new AbortController().signal, 5);
		const manager = core as unknown as Parameters<typeof turn.steer>[0];
		core.subscribe((event) => turn.handleEvent(event, manager));
		core.iterate();
		await turn.steer(manager, SESSION_ID, "use tabs");
		core.done();
		core.takeSteer();

		const settled = turn.settle(manager, SESSION_ID);
		expect(await isPending(settled)).toBe(true);

		core.get.mockResolvedValue({ status: "idle" });
		await expect(settled).resolves.toBeUndefined();
	});
});
