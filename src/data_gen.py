"""Deterministic generator for the Prompt2JSON-6D structured extraction benchmark.

Creates four strictly disjoint splits with zero prompt leakage:
  - train.jsonl     (in-distribution template pool A, entity pool A)
  - val.jsonl       (in-distribution template pool A, entity pool A, disjoint combinations)
  - test_id.jsonl   (in-distribution template pool A, entity pool A, disjoint combinations)
  - test_ood.jsonl  (100% HELD-OUT phrasing template pool B + HELD-OUT entity pool B + noise)

Every target JSON is validated against data/schema.json before saving.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

# ---------------------------------------------------------------------------
# Formal Schema Specification (single source of truth)
# ---------------------------------------------------------------------------

PRIORITIES = ["low", "medium", "high", "urgent"]

SCHEMA: dict[str, Any] = {
    "version": "1.0",
    "name": "Prompt2JSON-6D",
    "top_level_keys": ["domain", "action", "priority", "params"],
    "priorities": PRIORITIES,
    "domains": {
        "calendar_scheduling": {
            "actions": ["create_event", "reschedule_event", "cancel_event", "find_availability"],
            "params": {
                "title": {"type": "str", "nullable": False},
                "date": {"type": "str", "nullable": False},
                "time": {"type": "str", "nullable": True},
                "duration_minutes": {"type": "int", "nullable": True},
                "participants": {"type": "list_str", "nullable": False},
                "location": {"type": "str", "nullable": True},
            },
        },
        "it_support": {
            "actions": ["create_ticket", "escalate_ticket", "reset_access", "request_software"],
            "params": {
                "system": {"type": "str", "nullable": False},
                "issue_summary": {"type": "str", "nullable": False},
                "impact_scope": {"type": "enum", "values": ["individual", "team", "organization"], "nullable": False},
                "requester": {"type": "str", "nullable": False},
                "ticket_id": {"type": "str", "nullable": True},
            },
        },
        "ecommerce_order": {
            "actions": ["place_order", "track_shipment", "initiate_return", "modify_order"],
            "params": {
                "order_id": {"type": "str", "nullable": True},
                "item_name": {"type": "str", "nullable": False},
                "quantity": {"type": "int", "nullable": True},
                "reason": {"type": "str", "nullable": True},
                "express_shipping": {"type": "bool", "nullable": False},
            },
        },
        "travel_booking": {
            "actions": ["book_flight", "book_hotel", "cancel_trip", "modify_reservation"],
            "params": {
                "origin": {"type": "str", "nullable": True},
                "destination": {"type": "str", "nullable": False},
                "start_date": {"type": "str", "nullable": False},
                "end_date": {"type": "str", "nullable": True},
                "travelers": {"type": "int", "nullable": False},
                "cabin_or_tier": {"type": "enum", "values": ["economy", "business", "standard", "suite"], "nullable": False},
            },
        },
        "smart_home": {
            "actions": ["set_climate", "control_lighting", "lock_security", "schedule_routine"],
            "params": {
                "room": {"type": "str", "nullable": False},
                "device": {"type": "str", "nullable": False},
                "target_value": {"type": "str_or_int", "nullable": True},
                "state": {"type": "enum", "values": ["on", "off", "locked", "unlocked", "auto"], "nullable": False},
                "schedule_time": {"type": "str", "nullable": True},
            },
        },
        "data_reporting": {
            "actions": ["generate_report", "export_dataset", "create_alert", "run_query"],
            "params": {
                "metric": {"type": "str", "nullable": False},
                "time_range": {"type": "str", "nullable": False},
                "output_format": {"type": "enum", "values": ["pdf", "csv", "json", "dashboard"], "nullable": False},
                "threshold": {"type": "number", "nullable": True},
                "recipient": {"type": "str", "nullable": True},
            },
        },
    },
}

SYSTEM_INSTRUCTION = (
    "Extract a single valid JSON with keys domain, action, priority, params. "
    "Domains: calendar_scheduling, it_support, ecommerce_order, travel_booking, smart_home, data_reporting. "
    "Priorities: low, medium, high, urgent. Use null if unspecified. JSON only."
)

# ---------------------------------------------------------------------------
# Disjoint Entity Pools (Pool A = ID, Pool B = OOD)
# ---------------------------------------------------------------------------

ID_POOLS: dict[str, dict[str, list[Any]]] = {
    "shared": {
        "people": ["Maya Lin", "David Patel", "Elena Park", "Carlos Ruiz", "Hannah Kim", "Noah Brooks", "Priya Nair", "Lucas Meyer", "Sofia Chen", "Omar Hassan"],
        "dates": ["2027-01-12", "2027-01-18", "2027-02-03", "2027-02-14", "2027-03-05", "2027-03-21", "2027-04-09", "2027-04-27"],
        "end_dates": ["2027-01-16", "2027-01-22", "2027-02-07", "2027-02-19", "2027-03-10", "2027-03-25", "2027-04-14", "2027-05-02"],
        "times": ["09:00", "10:30", "13:15", "14:00", "15:30", "17:00", "18:45", "20:00"],
        "priority_cues": {
            "low": ["whenever convenient", "low priority", "no rush", "when you have a moment"],
            "medium": ["standard priority", "normal priority", "please handle this week", "regular request"],
            "high": ["high priority", "important", "as soon as possible", "needs prompt attention"],
            "urgent": ["urgent", "critical priority", "immediately", "emergency request"],
        },
    },
    "calendar_scheduling": {
        "titles": ["Q1 Roadmap Sync", "Design Critique", "Sprint Retro", "Vendor Onboarding", "Budget Review", "Security Walkthrough", "Hiring Debrief", "API Spec Review"],
        "locations": ["Room 3B", "Zoom", "Conference Hall A", "Google Meet", "Floor 5 Lounge", "Teams Call"],
        "durations": [15, 30, 45, 60, 90],
    },
    "it_support": {
        "systems": ["VPN Gateway", "Okta SSO", "GitLab Runner", "Jira Cloud", "Corporate WiFi", "Payroll Portal", "Slack Enterprise", "Postgres Staging"],
        "issues": ["login loop error", "certificate expiration", "slow query timeout", "broken webhook delivery", "locked MFA token", "permission denied error", "build agent crash", "license seat exhaustion"],
        "scopes": ["individual", "team", "organization"],
        "scope_cues": {
            "individual": ["only affecting me", "single user", "just my account"],
            "team": ["affecting the backend team", "our whole squad", "the design team"],
            "organization": ["company-wide outage", "entire organization", "all employees"],
        },
        "ticket_ids": ["IT-1042", "IT-2198", "IT-3305", "IT-4481", "IT-5017", "IT-6729"],
    },
    "ecommerce_order": {
        "items": ["USB-C Dock", "Mechanical Keyboard", "Ergonomic Mouse", "Noise-Canceling Headset", "27-Inch Monitor", "Laptop Stand", "Webcam Pro", "Thunderbolt Cable"],
        "order_ids": ["ORD-8821", "ORD-9043", "ORD-7315", "ORD-6620", "ORD-5184", "ORD-4490"],
        "reasons": ["damaged on arrival", "wrong size delivered", "missing power adapter", "ordered by mistake", "defective switch", "late delivery"],
        "quantities": [1, 2, 3, 4, 5],
    },
    "travel_booking": {
        "origins": ["Seattle", "Austin", "Chicago", "Boston", "Denver", "San Francisco"],
        "destinations": ["New York", "Toronto", "London", "Tokyo", "Berlin", "Singapore"],
        "travelers": [1, 2, 3, 4],
        "tiers": ["economy", "business", "standard", "suite"],
    },
    "smart_home": {
        "rooms": ["living room", "kitchen", "master bedroom", "home office", "garage", "hallway"],
        "devices": ["thermostat", "ceiling lights", "smart lock", "blinds", "air purifier", "porch lamp"],
        "targets": [68, 70, 72, "50%", "80%", "warm", "cool", 21],
        "states": ["on", "off", "locked", "unlocked", "auto"],
    },
    "data_reporting": {
        "metrics": ["daily active users", "checkout conversion rate", "monthly recurring revenue", "API p95 latency", "customer churn rate", "support ticket backlog"],
        "time_ranges": ["last 7 days", "last 30 days", "Q1 2027", "January 2027", "past 24 hours", "year to date"],
        "formats": ["pdf", "csv", "json", "dashboard"],
        "thresholds": [5, 10, 99.5, 250, 0.05, 1000],
    },
}

OOD_POOLS: dict[str, dict[str, list[Any]]] = {
    "shared": {
        "people": ["Amara Osei", "Mateo Silva", "Nadia Kowalski", "Liam O'Connor", "Zara Ahmed", "Kenji Sato", "Freya Lind", "Rafael Torres"],
        "dates": ["2027-06-11", "2027-07-04", "2027-08-19", "2027-09-22", "2027-10-08", "2027-11-15"],
        "end_dates": ["2027-06-15", "2027-07-09", "2027-08-24", "2027-09-28", "2027-10-12", "2027-11-20"],
        "times": ["08:15", "11:45", "12:30", "16:20", "19:10", "21:30"],
        "priority_cues": {
            "low": ["not urgent at all", "lowest priority", "can wait till later", "no hurry"],
            "medium": ["moderate priority", "medium urgency", "typical SLA", "normal turnaround"],
            "high": ["time-sensitive", "elevated priority", "pretty urgent", "top-tier importance"],
            "urgent": ["drop everything", "P0 emergency", "severe outage urgency", "right this minute"],
        },
    },
    "calendar_scheduling": {
        "titles": ["Architecture Jam", "Board Prep Call", "Data Governance Sync", "Launch Dry Run", "OKR Check-In", "Partner Demo"],
        "locations": ["Room 9C", "Webex", "Main Auditorium", "Huddle Pod 2", "Skype Bridge"],
        "durations": [20, 40, 50, 75, 120],
    },
    "it_support": {
        "systems": ["Confluence Wiki", "Snowflake Warehouse", "AWS IAM Console", "Datadog Agent", "Figma Org", "Zoom Rooms"],
        "issues": ["OAuth callback mismatch", "SSL handshake failure", "dashboard sync stuck", "2FA push not arriving", "read-only replica lag", "expired service key"],
        "scopes": ["individual", "team", "organization"],
        "scope_cues": {
            "individual": ["just me", "only my laptop", "single employee"],
            "team": ["entire analytics group", "the mobile team", "our marketing pod"],
            "organization": ["everyone across the firm", "org-wide", "all departments"],
        },
        "ticket_ids": ["IT-7812", "IT-8140", "IT-9255", "IT-9901"],
    },
    "ecommerce_order": {
        "items": ["Portable SSD 2TB", "Studio Microphone", "Standing Desk Mat", "Smart Coffee Mug", "LED Desk Bar", "Travel Backpack"],
        "order_ids": ["ORD-3012", "ORD-2277", "ORD-1904", "ORD-3849"],
        "reasons": ["screen flicker defect", "duplicate charge", "box arrived crushed", "incompatible connector", "wrong color shipped"],
        "quantities": [1, 2, 3, 6],
    },
    "travel_booking": {
        "origins": ["Miami", "Phoenix", "Portland", "Atlanta", "Dallas"],
        "destinations": ["Paris", "Sydney", "Amsterdam", "Seoul", "Zurich"],
        "travelers": [1, 2, 3, 5],
        "tiers": ["economy", "business", "standard", "suite"],
    },
    "smart_home": {
        "rooms": ["dining room", "basement", "nursery", "patio", "attic studio", "guest suite"],
        "devices": ["humidifier", "floor lamp", "deadbolt", "ceiling fan", "accent strips", "radiator valve"],
        "targets": [65, 74, "35%", "90%", "dim", "bright", 19],
        "states": ["on", "off", "locked", "unlocked", "auto"],
    },
    "data_reporting": {
        "metrics": ["gross margin percentage", "net promoter score", "checkout error rate", "weekly signups", "server CPU utilization", "refund volume"],
        "time_ranges": ["last 14 days", "last quarter", "September 2027", "past 6 months", "last 48 hours"],
        "formats": ["pdf", "csv", "json", "dashboard"],
        "thresholds": [2.5, 15, 85, 500, 0.02, 2000],
    },
}

OOD_DISTRACTORS = [
    "By the way, coffee machine on floor 2 is finally fixed.",
    "Sorry for the quick ping, just stepped out of another call.",
    "Thanks in advance — appreciate you handling this!",
    "FYI I will be offline for lunch in a few minutes.",
    "Please disregard my earlier draft message from yesterday.",
]

# ---------------------------------------------------------------------------
# Schema Validator
# ---------------------------------------------------------------------------

def validate_against_schema(obj: Any, schema: dict[str, Any] = SCHEMA) -> tuple[bool, str]:
    """Validate a parsed JSON object strictly against the Prompt2JSON-6D schema."""
    if not isinstance(obj, dict):
        return False, "root_not_dict"
    expected_top = set(schema["top_level_keys"])
    if set(obj.keys()) != expected_top:
        return False, f"wrong_top_keys:{sorted(obj.keys())}"

    domain = obj["domain"]
    if not isinstance(domain, str) or domain not in schema["domains"]:
        return False, f"invalid_domain:{domain}"

    d_spec = schema["domains"][domain]
    action = obj["action"]
    if not isinstance(action, str) or action not in d_spec["actions"]:
        return False, f"invalid_action:{action}"

    priority = obj["priority"]
    if not isinstance(priority, str) or priority not in schema["priorities"]:
        return False, f"invalid_priority:{priority}"

    params = obj["params"]
    if not isinstance(params, dict):
        return False, "params_not_dict"
    expected_params = set(d_spec["params"].keys())
    if set(params.keys()) != expected_params:
        return False, f"wrong_param_keys:{sorted(params.keys())}"

    for key, spec in d_spec["params"].items():
        val = params[key]
        if val is None:
            if not spec["nullable"]:
                return False, f"null_not_allowed:{key}"
            continue
        t = spec["type"]
        if t == "str":
            if not isinstance(val, str) or not val.strip():
                return False, f"bad_str:{key}"
        elif t == "int":
            if isinstance(val, bool) or not isinstance(val, int):
                return False, f"bad_int:{key}"
        elif t == "number":
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                return False, f"bad_number:{key}"
        elif t == "bool":
            if not isinstance(val, bool):
                return False, f"bad_bool:{key}"
        elif t == "str_or_int":
            if isinstance(val, bool) or not isinstance(val, (str, int)):
                return False, f"bad_str_or_int:{key}"
        elif t == "list_str":
            if not isinstance(val, list) or not all(isinstance(x, str) and x.strip() for x in val):
                return False, f"bad_list_str:{key}"
        elif t == "enum":
            if not isinstance(val, str) or val not in spec["values"]:
                return False, f"bad_enum:{key}={val}"
        else:
            return False, f"unknown_type:{t}"
    return True, "ok"


# ---------------------------------------------------------------------------
# Sample Builders (Domain-specific, ID vs OOD disjoint phrasing templates)
# ---------------------------------------------------------------------------

def _pick_priority(rng: random.Random) -> str:
    return rng.choice(PRIORITIES)


def _join_people(people: list[str]) -> str:
    if len(people) == 1:
        return people[0]
    if len(people) == 2:
        return f"{people[0]} and {people[1]}"
    return ", ".join(people[:-1]) + f", and {people[-1]}"


def _build_calendar(rng: random.Random, pools: dict, ood: bool) -> tuple[str, str, dict]:
    shared = pools["shared"]
    p = pools["calendar_scheduling"]
    action = rng.choice(SCHEMA["domains"]["calendar_scheduling"]["actions"])
    priority = _pick_priority(rng)
    pcue = rng.choice(shared["priority_cues"][priority])
    title = rng.choice(p["titles"])
    date = rng.choice(shared["dates"])
    time = rng.choice(shared["times"]) if rng.random() > 0.2 else None
    duration = rng.choice(p["durations"]) if rng.random() > 0.25 else None
    k = rng.choice([1, 2, 3])
    participants = sorted(rng.sample(shared["people"], k))
    location = rng.choice(p["locations"]) if rng.random() > 0.25 else None
    plist = _join_people(participants)

    t_part = f" at {time}" if time else ""
    d_part = f" for {duration} minutes" if duration else ""
    l_part = f" in {location}" if location else ""

    if not ood:
        verb = {
            "create_event": f"Schedule '{title}'",
            "reschedule_event": f"Move '{title}'",
            "cancel_event": f"Cancel '{title}'",
            "find_availability": f"Find open time for '{title}'",
        }[action]
        templates = [
            ("id_cal_1", f"{verb} on {date}{t_part}{d_part}{l_part} with {plist}. Priority: {pcue}."),
            ("id_cal_2", f"Please {verb.lower()} with {plist} on {date}{t_part}{d_part}{l_part} ({pcue})."),
            ("id_cal_3", f"Calendar request ({pcue}): {verb} on {date}{t_part}{d_part}{l_part}. Attendees: {plist}."),
        ]
    else:
        verb = {
            "create_event": f"put '{title}' on the calendar",
            "reschedule_event": f"shift the '{title}' meeting",
            "cancel_event": f"call off '{title}'",
            "find_availability": f"check free slots for '{title}'",
        }[action]
        templates = [
            ("ood_cal_1", f"Hey, could you {verb}? Date is {date}{t_part}{d_part}{l_part}, involving {plist} — {pcue}."),
            ("ood_cal_2", f"Quick ask — {pcue}: {plist} need to {verb} (target {date}{t_part}{d_part}{l_part})."),
        ]
    tid, text = rng.choice(templates)
    target = {
        "domain": "calendar_scheduling",
        "action": action,
        "priority": priority,
        "params": {
            "title": title,
            "date": date,
            "time": time,
            "duration_minutes": duration,
            "participants": participants,
            "location": location,
        },
    }
    return tid, text, target


def _build_it_support(rng: random.Random, pools: dict, ood: bool) -> tuple[str, str, dict]:
    shared = pools["shared"]
    p = pools["it_support"]
    action = rng.choice(SCHEMA["domains"]["it_support"]["actions"])
    priority = _pick_priority(rng)
    pcue = rng.choice(shared["priority_cues"][priority])
    system = rng.choice(p["systems"])
    issue = rng.choice(p["issues"])
    scope = rng.choice(p["scopes"])
    scue = rng.choice(p["scope_cues"][scope])
    requester = rng.choice(shared["people"])
    ticket_id = rng.choice(p["ticket_ids"]) if (action == "escalate_ticket" or rng.random() > 0.55) else None
    tk_part = f" (ticket {ticket_id})" if ticket_id else ""

    if not ood:
        phrase = {
            "create_ticket": f"Open an IT ticket for {system}{tk_part}",
            "escalate_ticket": f"Escalate the {system} ticket{tk_part}",
            "reset_access": f"Reset access for {system}{tk_part}",
            "request_software": f"Request software access for {system}{tk_part}",
        }[action]
        templates = [
            ("id_it_1", f"{phrase}: {issue}, {scue}. Requester: {requester}. Marked {pcue}."),
            ("id_it_2", f"{requester} asked to {phrase.lower()} due to {issue} ({scue}, {pcue})."),
            ("id_it_3", f"IT Support [{pcue}]: {phrase} — issue is '{issue}', scope: {scue}, submitted by {requester}."),
        ]
    else:
        phrase = {
            "create_ticket": f"log a new support case on {system}{tk_part}",
            "escalate_ticket": f"bump the existing {system} case up{tk_part}",
            "reset_access": f"restore login/access on {system}{tk_part}",
            "request_software": f"provision a license/install for {system}{tk_part}",
        }[action]
        templates = [
            ("ood_it_1", f"Heads up from {requester}: we hit '{issue}' ({scue}). Need to {phrase} — {pcue}."),
            ("ood_it_2", f"Can IT {phrase}? Context: {issue}, impact is {scue}. Filed for {requester}; {pcue}."),
        ]
    tid, text = rng.choice(templates)
    target = {
        "domain": "it_support",
        "action": action,
        "priority": priority,
        "params": {
            "system": system,
            "issue_summary": issue,
            "impact_scope": scope,
            "requester": requester,
            "ticket_id": ticket_id,
        },
    }
    return tid, text, target


def _build_ecommerce(rng: random.Random, pools: dict, ood: bool) -> tuple[str, str, dict]:
    shared = pools["shared"]
    p = pools["ecommerce_order"]
    action = rng.choice(SCHEMA["domains"]["ecommerce_order"]["actions"])
    priority = _pick_priority(rng)
    pcue = rng.choice(shared["priority_cues"][priority])
    item = rng.choice(p["items"])
    order_id = rng.choice(p["order_ids"]) if (action != "place_order" or rng.random() > 0.7) else None
    qty = rng.choice(p["quantities"]) if (action in ("place_order", "modify_order") or rng.random() > 0.4) else None
    reason = rng.choice(p["reasons"]) if (action == "initiate_return" or rng.random() > 0.65) else None
    express = rng.random() > 0.55

    oid_part = f" (order {order_id})" if order_id else ""
    qty_part = f" x{qty}" if qty is not None else ""
    rsn_part = f" because {reason}" if reason else ""
    ship_part = "with express shipping" if express else "with standard shipping"

    if not ood:
        phrase = {
            "place_order": f"Place an order for {item}{qty_part}{oid_part}",
            "track_shipment": f"Track the shipment for {item}{qty_part}{oid_part}",
            "initiate_return": f"Start a return for {item}{qty_part}{oid_part}",
            "modify_order": f"Modify the order for {item}{qty_part}{oid_part}",
        }[action]
        templates = [
            ("id_ec_1", f"{phrase} {ship_part}{rsn_part}. Priority: {pcue}."),
            ("id_ec_2", f"Order desk ({pcue}): please {phrase.lower()} {ship_part}{rsn_part}."),
            ("id_ec_3", f"Need to {phrase.lower()}{rsn_part}; {ship_part}. Handle as {pcue}."),
        ]
    else:
        phrase = {
            "place_order": f"buy {item}{qty_part}{oid_part}",
            "track_shipment": f"check where my {item}{qty_part}{oid_part} package is",
            "initiate_return": f"send back {item}{qty_part}{oid_part}",
            "modify_order": f"update my order containing {item}{qty_part}{oid_part}",
        }[action]
        exp_ood = "rush express delivery" if express else "regular ground delivery"
        templates = [
            ("ood_ec_1", f"Hi store team, I want to {phrase}{rsn_part} using {exp_ood} — {pcue}."),
            ("ood_ec_2", f"Could you help me {phrase}? Note: {exp_ood}{rsn_part}. Urgency: {pcue}."),
        ]
    tid, text = rng.choice(templates)
    target = {
        "domain": "ecommerce_order",
        "action": action,
        "priority": priority,
        "params": {
            "order_id": order_id,
            "item_name": item,
            "quantity": qty,
            "reason": reason,
            "express_shipping": express,
        },
    }
    return tid, text, target


def _build_travel(rng: random.Random, pools: dict, ood: bool) -> tuple[str, str, dict]:
    shared = pools["shared"]
    p = pools["travel_booking"]
    action = rng.choice(SCHEMA["domains"]["travel_booking"]["actions"])
    priority = _pick_priority(rng)
    pcue = rng.choice(shared["priority_cues"][priority])
    origin = rng.choice(p["origins"]) if (action == "book_flight" or rng.random() > 0.35) else None
    destination = rng.choice(p["destinations"])
    start_date = rng.choice(shared["dates"])
    end_date = rng.choice(shared["end_dates"]) if rng.random() > 0.3 else None
    travelers = rng.choice(p["travelers"])
    tier = rng.choice(p["tiers"])

    from_part = f" from {origin}" if origin else ""
    end_part = f" returning {end_date}" if end_date else ""

    if not ood:
        phrase = {
            "book_flight": f"Book a flight{from_part} to {destination}",
            "book_hotel": f"Book a hotel{from_part} in {destination}",
            "cancel_trip": f"Cancel the trip{from_part} to {destination}",
            "modify_reservation": f"Modify the reservation{from_part} to {destination}",
        }[action]
        templates = [
            ("id_tr_1", f"{phrase} starting {start_date}{end_part} for {travelers} traveler(s), {tier} tier. {pcue}."),
            ("id_tr_2", f"Travel request [{pcue}]: {phrase}, dates {start_date}{end_part}, party size {travelers}, {tier} class."),
            ("id_tr_3", f"Please {phrase.lower()} ({travelers} traveler(s), {tier}) departing {start_date}{end_part}. Marked {pcue}."),
        ]
    else:
        phrase = {
            "book_flight": f"grab plane tickets{from_part} heading to {destination}",
            "book_hotel": f"reserve lodging in {destination}{from_part}",
            "cancel_trip": f"call off travel plans{from_part} to {destination}",
            "modify_reservation": f"change the existing booking{from_part} to {destination}",
        }[action]
        templates = [
            ("ood_tr_1", f"Travel desk, can we {phrase}? Start {start_date}{end_part}, {travelers} people, {tier} option ({pcue})."),
            ("ood_tr_2", f"Looking to {phrase} — {pcue}. {travelers} traveler(s), {tier}, starting {start_date}{end_part}."),
        ]
    tid, text = rng.choice(templates)
    target = {
        "domain": "travel_booking",
        "action": action,
        "priority": priority,
        "params": {
            "origin": origin,
            "destination": destination,
            "start_date": start_date,
            "end_date": end_date,
            "travelers": travelers,
            "cabin_or_tier": tier,
        },
    }
    return tid, text, target


def _build_smart_home(rng: random.Random, pools: dict, ood: bool) -> tuple[str, str, dict]:
    shared = pools["shared"]
    p = pools["smart_home"]
    action = rng.choice(SCHEMA["domains"]["smart_home"]["actions"])
    priority = _pick_priority(rng)
    pcue = rng.choice(shared["priority_cues"][priority])
    room = rng.choice(p["rooms"])
    device = rng.choice(p["devices"])
    target_value = rng.choice(p["targets"]) if rng.random() > 0.25 else None
    state = rng.choice(p["states"])
    schedule_time = rng.choice(shared["times"]) if (action == "schedule_routine" or rng.random() > 0.5) else None

    val_part = f" to {target_value}" if target_value is not None else ""
    sch_part = f" at {schedule_time}" if schedule_time else ""

    if not ood:
        phrase = {
            "set_climate": f"Adjust climate via {device} in {room}",
            "control_lighting": f"Control lighting using {device} in {room}",
            "lock_security": f"Update security for {device} in {room}",
            "schedule_routine": f"Schedule routine for {device} in {room}",
        }[action]
        templates = [
            ("id_sh_1", f"{phrase}: set state {state}{val_part}{sch_part}. Priority: {pcue}."),
            ("id_sh_2", f"Home automation ({pcue}): {phrase.lower()}, state={state}{val_part}{sch_part}."),
            ("id_sh_3", f"Please {phrase.lower()} to state {state}{val_part}{sch_part} ({pcue})."),
        ]
    else:
        phrase = {
            "set_climate": f"tweak temperature on the {room} {device}",
            "control_lighting": f"adjust lights on the {room} {device}",
            "lock_security": f"secure the {room} {device}",
            "schedule_routine": f"set up a timed routine on the {room} {device}",
        }[action]
        templates = [
            ("ood_sh_1", f"Smart home, could you {phrase}? Desired state is {state}{val_part}{sch_part} — {pcue}."),
            ("ood_sh_2", f"Need to {phrase} ({state}{val_part}{sch_part}). Handle with {pcue}."),
        ]
    tid, text = rng.choice(templates)
    target = {
        "domain": "smart_home",
        "action": action,
        "priority": priority,
        "params": {
            "room": room,
            "device": device,
            "target_value": target_value,
            "state": state,
            "schedule_time": schedule_time,
        },
    }
    return tid, text, target


def _build_data_reporting(rng: random.Random, pools: dict, ood: bool) -> tuple[str, str, dict]:
    shared = pools["shared"]
    p = pools["data_reporting"]
    action = rng.choice(SCHEMA["domains"]["data_reporting"]["actions"])
    priority = _pick_priority(rng)
    pcue = rng.choice(shared["priority_cues"][priority])
    metric = rng.choice(p["metrics"])
    time_range = rng.choice(p["time_ranges"])
    output_format = rng.choice(p["formats"])
    threshold = rng.choice(p["thresholds"]) if (action == "create_alert" or rng.random() > 0.55) else None
    recipient = rng.choice(shared["people"]) if rng.random() > 0.3 else None

    thr_part = f" with threshold {threshold}" if threshold is not None else ""
    rec_part = f" and send to {recipient}" if recipient else ""

    if not ood:
        phrase = {
            "generate_report": f"Generate a report on {metric}",
            "export_dataset": f"Export dataset for {metric}",
            "create_alert": f"Create an alert for {metric}",
            "run_query": f"Run a query on {metric}",
        }[action]
        templates = [
            ("id_dr_1", f"{phrase} for {time_range} as {output_format}{thr_part}{rec_part}. Priority: {pcue}."),
            ("id_dr_2", f"Analytics ({pcue}): {phrase} covering {time_range}, format {output_format}{thr_part}{rec_part}."),
            ("id_dr_3", f"Please {phrase.lower()} ({time_range}) exported in {output_format}{thr_part}{rec_part} — {pcue}."),
        ]
    else:
        phrase = {
            "generate_report": f"compile a summary report of {metric}",
            "export_dataset": f"dump raw data for {metric}",
            "create_alert": f"wire up monitoring alerts on {metric}",
            "run_query": f"execute an ad-hoc SQL pull for {metric}",
        }[action]
        templates = [
            ("ood_dr_1", f"Data team, mind helping {phrase}? Window: {time_range}, output: {output_format}{thr_part}{rec_part} ({pcue})."),
            ("ood_dr_2", f"Quick analytics ask ({pcue}): {phrase} over {time_range} as {output_format}{thr_part}{rec_part}."),
        ]
    tid, text = rng.choice(templates)
    target = {
        "domain": "data_reporting",
        "action": action,
        "priority": priority,
        "params": {
            "metric": metric,
            "time_range": time_range,
            "output_format": output_format,
            "threshold": threshold,
            "recipient": recipient,
        },
    }
    return tid, text, target


DOMAIN_BUILDERS = {
    "calendar_scheduling": _build_calendar,
    "it_support": _build_it_support,
    "ecommerce_order": _build_ecommerce,
    "travel_booking": _build_travel,
    "smart_home": _build_smart_home,
    "data_reporting": _build_data_reporting,
}


def _normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _generate_split(
    rng: random.Random,
    per_domain: int,
    pools: dict,
    ood: bool,
    split_name: str,
    seen_prompts: set[str],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for domain, builder in DOMAIN_BUILDERS.items():
        count = 0
        attempts = 0
        while count < per_domain:
            attempts += 1
            if attempts > per_domain * 50:
                raise RuntimeError(f"Could not generate enough unique samples for {split_name}/{domain}")
            tid, prompt, target = builder(rng, pools, ood=ood)
            if ood and rng.random() < 0.45:
                prompt = f"{prompt} {rng.choice(OOD_DISTRACTORS)}"
            if ood and rng.random() < 0.25:
                prompt = prompt.lower()
            norm = _normalize_text(prompt)
            if norm in seen_prompts:
                continue
            ok, reason = validate_against_schema(target)
            if not ok:
                raise ValueError(f"Generated invalid target for {domain}: {reason} -> {target}")
            seen_prompts.add(norm)
            records.append(
                {
                    "id": f"{split_name}_{domain[:4]}_{count:04d}",
                    "split": split_name,
                    "domain": domain,
                    "template_id": tid,
                    "user_prompt": prompt,
                    "target_json": json.dumps(target, ensure_ascii=False),
                    "target_obj": target,
                }
            )
            count += 1
    rng.shuffle(records)
    return records


def verify_no_leakage(splits: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Assert zero normalized prompt overlap and zero ID/OOD template overlap."""
    sets = {k: {_normalize_text(r["user_prompt"]) for r in v} for k, v in splits.items()}
    names = list(sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = sets[names[i]] & sets[names[j]]
            assert not overlap, f"Data leakage between {names[i]} and {names[j]}: {len(overlap)} overlaps"

    id_templates = {r["template_id"] for k in ("train", "val", "test_id") for r in splits[k]}
    ood_templates = {r["template_id"] for r in splits["test_ood"]}
    assert id_templates.isdisjoint(ood_templates), f"Template leakage: {id_templates & ood_templates}"

    return {
        "prompt_overlap_count": 0,
        "id_template_count": len(id_templates),
        "ood_template_count": len(ood_templates),
        "template_overlap_count": 0,
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def generate_all(config_path: str = "configs/experiment_config.yaml") -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    dcfg = cfg["data"]
    out_dir = Path(dcfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(int(dcfg["seed"]))
    seen_prompts: set[str] = set()

    train = _generate_split(rng, dcfg["train_per_domain"], ID_POOLS, ood=False, split_name="train", seen_prompts=seen_prompts)
    val = _generate_split(rng, dcfg["val_per_domain"], ID_POOLS, ood=False, split_name="val", seen_prompts=seen_prompts)
    test_id = _generate_split(rng, dcfg["test_id_per_domain"], ID_POOLS, ood=False, split_name="test_id", seen_prompts=seen_prompts)
    test_ood = _generate_split(rng, dcfg["test_ood_per_domain"], OOD_POOLS, ood=True, split_name="test_ood", seen_prompts=seen_prompts)

    splits = {"train": train, "val": val, "test_id": test_id, "test_ood": test_ood}
    leakage = verify_no_leakage(splits)

    for name, rows in splits.items():
        write_jsonl(out_dir / f"{name}.jsonl", rows)

    with (out_dir / "schema.json").open("w", encoding="utf-8") as f:
        json.dump({"system_instruction": SYSTEM_INSTRUCTION, "schema": SCHEMA}, f, indent=2)

    stats = {
        "benchmark": SCHEMA["name"],
        "seed": dcfg["seed"],
        "splits": {
            name: {
                "n": len(rows),
                "domains": dict(sorted(Counter(r["domain"] for r in rows).items())),
                "priorities": dict(sorted(Counter(r["target_obj"]["priority"] for r in rows).items())),
                "avg_prompt_chars": round(sum(len(r["user_prompt"]) for r in rows) / len(rows), 1),
                "avg_target_chars": round(sum(len(r["target_json"]) for r in rows) / len(rows), 1),
            }
            for name, rows in splits.items()
        },
        "total_examples": sum(len(rows) for rows in splits.values()),
        "leakage_checks": leakage,
    }
    with (out_dir / "dataset_stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    return stats


if __name__ == "__main__":
    s = generate_all()
    print(json.dumps(s, indent=2))

