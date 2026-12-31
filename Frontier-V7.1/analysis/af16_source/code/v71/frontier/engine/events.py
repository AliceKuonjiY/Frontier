"""The Trace subset of Frontier event types. Queue ties use per-run creation order."""
from dataclasses import dataclass
from enum import IntEnum
from typing import Callable


class EventType(IntEnum):
    REQUEST_ARRIVAL = 1
    REPLICA_SCHEDULE = 3
    BATCH_STAGE_END = 4
    KV_CACHE_TRANSFER_START = 14
    KV_CACHE_TRANSFER_END = 15
    M2N_TRANSFER_END = 17


@dataclass(frozen=True, slots=True)
class ServiceEvent:
    ms: float
    event_type: EventType
    callback: Callable
    args: tuple
    id: int

    @property
    def time(self):
        return self.ms / 1000.0

    def handle_event(self, scheduler, metrics_store=None):
        self.callback(*self.args)
        return []
