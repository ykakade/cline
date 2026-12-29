import { type ContentBlock, RequestError } from "@agentclientprotocol/sdk";
import type { ClineCore, CoreSessionEvent } from "@cline/core";

/**
 * ACP extension request that adds a message to the running prompt turn.
 *
 * ACP has no native mid-turn steering yet. This is the method name, request and
 * response shape that other ACP agents and clients already share, advertised as
 * `_meta.steering.supported` in the `initialize` response.
 */
export const SESSION_STEERING_METHOD = "_session/steering";

export type SessionSteeringResponse =
	/** The running turn takes the message at its next model request. */
	| { outcome: "injected" }
	/** Nothing is running; the client should send a normal `session/prompt`. */
	| { outcome: "promptRequired"; reason: "noRunningTurn" };

export const STEERING_PROMPT_REQUIRED = {
	outcome: "promptRequired",
	reason: "noRunningTurn",
} satisfies SessionSteeringResponse;

export function parseSteeringRequest(params: Record<string, unknown>): {
	sessionId: string;
	prompt: ContentBlock[];
} {
	const { sessionId, prompt } = params;
	if (typeof sessionId !== "string" || !sessionId) {
		throw RequestError.invalidParams(
			{ field: "sessionId" },
			"sessionId must be a non-empty string",
		);
	}
	if (!Array.isArray(prompt)) {
		throw RequestError.invalidParams(
			{ field: "prompt" },
			"prompt must be an array of content blocks",
		);
	}
	return { sessionId, prompt: prompt as ContentBlock[] };
}

/**
 * The runtime can only inject text into a running turn, so other content is
 * refused rather than silently dropped. The client can still send it as a prompt.
 */
export function steeringTextFromBlocks(blocks: ContentBlock[]): string {
	const texts = blocks.map((block) => {
		if (block?.type !== "text" || typeof block.text !== "string") {
			throw RequestError.invalidParams(
				{ field: "prompt" },
				"a running turn can only be steered with text content",
			);
		}
		return block.text;
	});
	const text = texts.join("\n").trim();
	if (!text) {
		throw RequestError.invalidParams(
			{ field: "prompt" },
			"prompt cannot be empty",
		);
	}
	return text;
}

type TurnSessionManager = Pick<
	ClineCore,
	"abort" | "get" | "pendingPrompts" | "send"
>;

interface FollowUpResult {
	finishReason: string;
	/** Final text, or the error message when the run failed. */
	text: string;
}

const DEFAULT_WATCHDOG_INTERVAL_MS = 5_000;

/**
 * One `session/prompt` turn, including the steers it accepted.
 *
 * The runtime hands a steer to the model at the next model request. A steer that
 * arrives after the last request of a run is not dropped: the runtime starts
 * another run for it. ACP clients only expect updates while a prompt is open, so
 * the prompt has to outlive its first run until every accepted steer has been
 * dealt with. This class follows the session events to know when that is.
 */
export class AcpTurn {
	/** Resolves once a run is in progress, or the turn ended without one. */
	readonly ready: Promise<void>;

	private resolveReady!: () => void;
	private started = false;
	private closed = false;
	private runActive = true;
	/** Set while the active run is one the runtime started for a late steer. */
	private followUp?: { running: boolean };
	private followUpResult?: FollowUpResult;
	/** Ids of accepted steers the runtime has not handed to the model yet. */
	private readonly undelivered = new Set<string>();
	private steersInFlight = 0;
	private readonly waiters = new Set<() => void>();

	constructor(
		private readonly signal: AbortSignal,
		private readonly watchdogIntervalMs = DEFAULT_WATCHDOG_INTERVAL_MS,
	) {
		this.ready = new Promise((resolve) => {
			this.resolveReady = resolve;
		});
	}

	/** True while a steer can still reach the model within this turn. */
	get steerable(): boolean {
		return this.started && !this.closed && !this.signal.aborted;
	}

	handleEvent(event: CoreSessionEvent, sessionManager?: TurnSessionManager) {
		switch (event.type) {
			case "agent_event": {
				const { event: agentEvent, teamRole } = event.payload;
				// Subagents and teammates finish independently of the turn.
				if (agentEvent.parentAgentId || teamRole === "teammate") return;
				if (agentEvent.type === "done") {
					if (!this.followUp) {
						this.runActive = false;
					} else if (this.followUp.running) {
						// Only the result is of use here. Over the hub this event can be
						// a repeat for the previous run, so it does not end this one.
						this.followUpResult = {
							finishReason: agentEvent.reason,
							text: agentEvent.text,
						};
					}
				} else {
					this.markStarted();
					if (agentEvent.type === "iteration_start") {
						this.markFollowUpRunning(event.payload.sessionId, sessionManager);
					}
				}
				break;
			}
			case "pending_prompts":
				for (const prompt of event.payload.prompts) {
					if (prompt.delivery === "steer") this.undelivered.add(prompt.id);
				}
				break;
			case "pending_prompt_submitted":
				if (!this.undelivered.delete(event.payload.id)) return;
				// Submitted outside a run: the runtime is starting one for it.
				if (!this.runActive) {
					this.runActive = true;
					this.followUp = { running: false };
					this.followUpResult = undefined;
				}
				break;
			case "status": {
				const { status } = event.payload;
				if (!this.followUp) return;
				if (status === "running" || status === "pending") {
					this.markFollowUpRunning(event.payload.sessionId, sessionManager);
				} else if (this.followUp.running || status === "failed") {
					// Leaving the running status is what ends a follow-up run: the hub
					// does not reliably forward `done` for runs it starts itself. The
					// previous run's idle status can still arrive late, hence the
					// check that this run was seen running first.
					this.runActive = false;
					this.followUp = undefined;
				}
				break;
			}
			case "ended":
				if (event.payload.reason === "error") this.close();
				break;
			default:
				return;
		}
		this.notify();
	}

	/** Returns false when the turn ended before it could take the message. */
	async steer(
		sessionManager: TurnSessionManager,
		sessionId: string,
		prompt: string,
	): Promise<boolean> {
		if (!this.steerable) return false;
		this.steersInFlight += 1;
		try {
			await sessionManager.send({ sessionId, prompt, delivery: "steer" });
			if (this.signal.aborted) {
				// Cancelled while the message was on its way.
				this.withdrawUndelivered(sessionManager, sessionId);
				return false;
			}
			return true;
		} finally {
			this.steersInFlight -= 1;
			this.notify();
		}
	}

	/**
	 * Take back steers the model has not seen. Without this the runtime starts a
	 * new run for them as soon as the cancelled or failed one is over.
	 */
	withdrawUndelivered(
		sessionManager: TurnSessionManager,
		sessionId: string,
	): void {
		for (const promptId of this.undelivered) {
			sessionManager.pendingPrompts
				.delete({ sessionId, promptId })
				.catch(() => {});
		}
		this.undelivered.clear();
		this.notify();
	}

	/**
	 * Wait until every accepted steer is dealt with, after the prompt's own run
	 * returned. Resolves with the result of the last follow-up run, if one ran and
	 * reported it.
	 */
	async settle(
		sessionManager: TurnSessionManager,
		sessionId: string,
	): Promise<FollowUpResult | undefined> {
		if (!this.followUp) this.runActive = false;
		let idlePolls = 0;
		while (!this.settled) {
			const changed = await this.waitForChange();
			if (changed || this.settled) {
				idlePolls = 0;
				continue;
			}
			// No event for a while: make sure one was not lost, for example to a
			// dropped hub connection. A single idle reading is not enough, because
			// a follow-up run is still idle while it is being prepared.
			const status = await sessionManager
				.get(sessionId)
				.then((record) => record?.status)
				.catch(() => undefined);
			idlePolls =
				status === "running" || status === "pending" ? 0 : idlePolls + 1;
			if (idlePolls >= 2) break;
		}
		this.close();
		return this.followUpResult;
	}

	/** End the turn; anything waiting on it resolves. */
	close(): void {
		this.closed = true;
		this.resolveReady();
		this.notify();
	}

	private get settled(): boolean {
		return (
			this.closed ||
			(!this.runActive &&
				this.steersInFlight === 0 &&
				this.undelivered.size === 0)
		);
	}

	private markStarted(): void {
		this.started = true;
		this.resolveReady();
	}

	private markFollowUpRunning(
		sessionId: string,
		sessionManager?: TurnSessionManager,
	): void {
		if (!this.followUp || this.followUp.running) return;
		this.followUp.running = true;
		// The cancel hit the gap between two runs, where there was nothing to
		// abort yet.
		if (this.signal.aborted) {
			sessionManager?.abort(sessionId, this.signal.reason).catch(() => {});
		}
	}

	private notify(): void {
		for (const waiter of [...this.waiters]) waiter();
	}

	/** Resolves true on a state change, false when the watchdog interval passes. */
	private waitForChange(): Promise<boolean> {
		return new Promise((resolve) => {
			const finish = (changed: boolean) => {
				clearTimeout(timer);
				this.waiters.delete(onChange);
				resolve(changed);
			};
			const onChange = () => finish(true);
			const timer = setTimeout(() => finish(false), this.watchdogIntervalMs);
			this.waiters.add(onChange);
		});
	}
}
