"""M5/M7 task-ownership (lease) tests."""

from __future__ import annotations

import time

import pytest

from kinetic_sdk.agent import TaskLease, TaskOwnershipError, TaskOwnershipRegistry


def test_acquire_release_is_idempotent():
    reg = TaskOwnershipRegistry()
    lease = reg.try_acquire("t1", "owner1", ttl_seconds=60)
    assert isinstance(lease, TaskLease)
    assert reg.is_owner("t1", "owner1")
    assert reg.release("t1", "owner1")
    assert not reg.is_owner("t1", "owner1")
    assert not reg.release("t1", "owner1")  # idempotent no-op


def test_second_owner_is_rejected_while_lease_alive():
    reg = TaskOwnershipRegistry()
    reg.try_acquire("t1", "owner1", ttl_seconds=60)
    with pytest.raises(TaskOwnershipError):
        reg.try_acquire("t1", "owner2", ttl_seconds=60)


def test_same_owner_reacquires_as_noop():
    reg = TaskOwnershipRegistry()
    a = reg.try_acquire("t1", "o", ttl_seconds=60)
    b = reg.try_acquire("t1", "o", ttl_seconds=60)
    assert a is b


def test_only_owner_can_renew_or_release():
    reg = TaskOwnershipRegistry()
    reg.try_acquire("t1", "o1", ttl_seconds=60)
    with pytest.raises(TaskOwnershipError):
        reg.renew("t1", "o2")
    # release by a non-owner is a safe no-op (returns False), never steals.
    assert reg.release("t1", "o2") is False
    assert reg.is_owner("t1", "o1")
    renewed = reg.renew("t1", "o1", ttl_seconds=120)
    assert renewed.ttl_seconds == 120


def test_expired_lease_can_be_taken_over():
    reg = TaskOwnershipRegistry()
    reg.try_acquire("t1", "o1", ttl_seconds=0.01)
    time.sleep(0.05)
    # stale owner detected; new owner may acquire
    lease2 = reg.try_acquire("t1", "o2", ttl_seconds=60)
    assert lease2.owner_id == "o2"
    assert reg.owner("t1") == "o2"


def test_release_all_for_owner():
    reg = TaskOwnershipRegistry()
    reg.try_acquire("a", "o1")
    reg.try_acquire("b", "o1")
    reg.try_acquire("c", "o2")
    assert reg.release_all("o1") == 2
    assert reg.try_acquire("a", "o2") is not None