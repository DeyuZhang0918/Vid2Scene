"""Bound the work issued by scene agents and audit their versioned handoffs."""

from collections import Counter
from threading import Lock

from src.scene_agent.state import write_json_atomic


class AgentBudgetExhausted(RuntimeError):
    pass


class AgentBudget:
    def __init__(self, path, max_calls, max_metered_tokens):
        self.path = path
        self.max_calls = max_calls
        self.max_metered_tokens = max_metered_tokens
        self.calls = Counter()
        self.usage = Counter()
        self.known_usage = 0
        self.in_flight = 0
        self.lock = Lock()
        self.save()

    def _metered(self):
        return max(0, self.usage["inputTokens"] - self.usage["cacheReadTokens"]) + self.usage["outputTokens"]

    def _reason(self):
        if self.max_metered_tokens and self._metered() >= self.max_metered_tokens:
            return "metered_tokens"
        if self.max_calls and self.calls.total() >= self.max_calls:
            return "agent_calls"
        return None

    def snapshot(self):
        with self.lock:
            return self._snapshot()

    def _snapshot(self):
        return {
            "max_calls": self.max_calls, "max_metered_tokens": self.max_metered_tokens,
            "calls": self.calls.total(), "calls_by_role": dict(self.calls), "in_flight": self.in_flight,
            "reported_usage": dict(self.usage), "calls_with_reported_usage": self.known_usage,
            "metered_tokens": self._metered(), "exhausted": self._reason(),
        }

    def save(self):
        write_json_atomic(self.path, self._snapshot())

    def start(self, role):
        with self.lock:
            if (reason := self._reason()) is not None:
                raise AgentBudgetExhausted(f"Scene Agent budget reached: {reason}")
            self.calls[role] += 1
            self.in_flight += 1
            self.save()

    def finish(self, usage):
        with self.lock:
            self.in_flight -= 1
            recognized = {key: value for key, value in (usage or {}).items()
                          if key in {"inputTokens", "outputTokens", "cacheReadTokens", "reasoningTokens"}
                          and type(value) is int and value >= 0}
            if recognized.get("inputTokens") or recognized.get("outputTokens"):
                self.usage.update(recognized)
                self.known_usage += 1
            self.save()


class BudgetedRunner:
    def __init__(self, runner, budget, role):
        self.runner = runner
        self.budget = budget
        self.role = role

    def __getattr__(self, name):
        return getattr(self.runner, name)

    def run(self, *args, **kwargs):
        self.budget.start(self.role)
        result = None
        try:
            result = self.runner.run(*args, **kwargs)
            return result
        finally:
            self.budget.finish((result or {}).get("usage"))


ROUTES = {
    "critic": {"evidence", "planner", "modeler", "removal", "stop"},
    "planner": {"evidence", "critic", "modeler", "stop"},
    "modeler": {"evidence", "planner", "critic", "stop"},
    "verifier": {"evidence", "stop"},
}


def handoff_prompt(role):
    choices = "|".join(sorted(ROUTES[role]))
    return (
        'For an autonomous handoff, include "handoff": '
        f'{{"to":"{choices}","reason":"what the next specialist should resolve"}}. '
        'Choose evidence when an original track, frame, object identity, or view needs checking. '
        'Choose stop when the issue is resolved or evidence cannot justify a change. '
        'You may only hand off work on the current object. The runtime owns the scene version.'
    )


class HandoffLedger:
    def __init__(self, path, max_total, max_per_object):
        self.path = path
        self.max_total = max_total
        self.max_per_object = max_per_object
        self.events = []
        self.counts = Counter()
        self.lock = Lock()
        self.save()

    def save(self):
        write_json_atomic(self.path, {
            "max_handoffs": self.max_total, "max_handoffs_per_object_per_round": self.max_per_object,
            "followed": self.counts.total(), "events": self.events,
        })

    def record(self, packet, sender, request, *, denied=None):
        request = request if isinstance(request, dict) else {}
        destination, reason = request.get("to"), request.get("reason")
        with self.lock:
            key = (packet["round"], packet["instance_id"])
            if not isinstance(destination, str) or destination not in ROUTES[sender] or not isinstance(reason, str) or not reason.strip():
                denied = denied or "invalid_handoff"
            elif destination != "stop":
                if self.max_total and self.counts.total() >= self.max_total:
                    denied = denied or "run_handoff_limit"
                elif self.max_per_object and self.counts[key] >= self.max_per_object:
                    denied = denied or "object_handoff_limit"
                if denied is None:
                    self.counts[key] += 1
            event = {
                **packet, "sequence": len(self.events) + 1, "from": sender,
                "to": destination if isinstance(destination, str) else None,
                "reason": reason.strip()[:800] if isinstance(reason, str) else None,
                "status": "denied" if denied else "stopped" if destination == "stop" else "followed",
                "denied_reason": denied,
            }
            self.events.append(event)
            self.save()
            return destination if denied is None else None
