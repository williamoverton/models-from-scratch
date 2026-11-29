from itertools import pairwise
from decimal import Decimal

from ...schema_types import (
    Decision,
    Parameter,
    Schema,
    Task,
    Tool,
    direct_case,
    Assistant,
    Call,
    User,
)


def cases(rng, count):
    for _ in range(count):
        sent = rng.choice((100, 200, 500, 1000))
        received = rng.randint(0, sent)
        yield {"sent": str(sent), "received": str(received)}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(sent, received):
    loss = (Decimal(sent) - Decimal(received)) * 100 / Decimal(sent)
    return f"{loss:.1f}%"


def resolve_missing(sent, received):
    return str(int(sent) - int(received))


def gap_variation_cases(rng, count):
    for _ in range(count):
        timestamps = sorted(rng.sample(range(1, 200), rng.randint(4, 8)))
        yield {"arrival_times_ms": ", ".join(map(str, timestamps))}


def resolve_gap_variation(arrival_times_ms):
    gaps = [
        second - first
        for first, second in pairwise(map(int, arrival_times_ms.split(",")))
    ]
    return str(max(gaps) - min(gaps))


def duplicates_cases(rng, count):
    for _ in range(count):
        start = rng.randint(10, 300)
        ids = rng.sample(range(start, start + 16), 6)
        ids.extend(rng.choices(ids, k=rng.randint(0, 5)))
        rng.shuffle(ids)
        yield {"packet_ids": ", ".join(map(str, ids))}


def resolve_duplicates(packet_ids):
    entries = [int(packet_id) for packet_id in packet_ids.split(",")]
    return str(len(entries) - len(set(entries)))


SCHEMA = Schema(
    id="network_packet_loss_percentage",
    tools=(
        Tool(
            id="network_packet_loss_percentage",
            names=(
                "calculate_packet_loss",
                "compute_packet_loss_percent",
                "calculate_lost_packet_percentage",
                "determine_packet_loss_rate",
                "compute_network_loss_percentage",
                "calculate_loss_from_counts",
                "find_packet_loss_percent",
                "derive_packet_loss_rate",
                "compute_lost_traffic_percentage",
                "calculate_packet_loss_ratio",
            ),
            descriptions=(
                "Calculate packet loss percentage to one decimal place.",
                "Compute lost packets as a percentage of packets sent.",
                "Calculate (sent minus received) divided by sent as a percentage to one decimal place.",
                "Determine the percentage of sent packets that did not arrive, to one decimal.",
                "Compute packet loss from sent and received counts and format it to one decimal place.",
                "Find the lost share of sent packets as a percentage rounded to one decimal.",
                "Calculate the difference between sent and received packets as a percentage of sent.",
                "Express packet loss relative to packets sent with one decimal place.",
                "Use sent and received packet counts to calculate the lost percentage.",
                "Return the packet loss percentage from the sent and received counts to one decimal.",
            ),
            parameters=(
                Parameter(names=("sent", "packets_sent")),
                Parameter(names=("received", "packets_received")),
            ),
        ),
        Tool(
            id="count_missing_packets",
            names=("count_missing_packets",),
            descriptions=(
                "Return the raw number of sent packets that did not arrive.",
            ),
            parameters=(Parameter(("sent",)), Parameter(("received",))),
        ),
        Tool(
            id="calculate_packet_arrival_percent",
            names=("calculate_packet_arrival_percent",),
            descriptions=("Return received packets as a percentage of sent packets.",),
            parameters=(Parameter(("received",)), Parameter(("sent",))),
        ),
        Tool(
            id="summarize_packet_delay_variation",
            names=("summarize_packet_delay_variation",),
            descriptions=("Calculate variation in timing between packet arrivals.",),
            parameters=(Parameter(("arrival_times_ms",)),),
        ),
        Tool(
            id="count_duplicate_packet_ids",
            names=("count_duplicate_packet_ids",),
            descriptions=(
                "Count repeated sequence numbers in a received packet list.",
            ),
            parameters=(Parameter(("packet_ids",)),),
        ),
    ),
    tasks=(
        Task(
            id="loss",
            traces=(
                (
                    User(
                        (
                            "Of {sent} packets sent, {received} arrived. Calculate packet loss as (sent - received) / sent × 100, to one decimal place.",
                            "Calculate the lost percentage for {sent} sent and {received} received packets: (sent - received) / sent × 100, one decimal place.",
                            "A total of {sent} packets were sent and {received} received. What percentage was lost? Use (sent - received) / sent × 100 and one decimal place.",
                            "Find packet loss for {sent} sent and {received} received, calculating (sent - received) / sent × 100 to one decimal place.",
                            "With {sent} packets transmitted and {received} arriving, express loss as (sent - received) / sent × 100, to one decimal place.",
                            "What is the packet loss percentage if {sent} were sent and {received} received? Compute (sent - received) / sent × 100 to one decimal.",
                            "For {sent} sent packets and {received} received packets, calculate (sent - received) / sent × 100 and give the loss to one decimal place.",
                            "Determine the percentage lost when {sent} packets are sent and {received} arrive. Use (sent - received) / sent × 100, one decimal place.",
                            "Out of {sent} packets sent, {received} were received. Report loss to one decimal using (sent - received) / sent × 100.",
                            "Compute the loss rate for {sent} sent and {received} received packets as (sent - received) / sent × 100, rounded to one decimal place.",
                            "How much packet loss occurred with {sent} sent and {received} received? Give (sent - received) / sent × 100 to one decimal place.",
                            "Using (sent - received) / sent × 100, calculate the packet loss percentage to one decimal for {sent} sent and {received} received.",
                        )
                    ),
                    Call("network_packet_loss_percentage"),
                    Assistant(("Packet loss: {result}.", "Loss is {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="missing",
            traces=(
                (
                    User(
                        (
                            "The test log shows {sent} packets sent and {received} received. How many never arrived? Give a count, not a percentage.",
                            "In the recorded trial, {received} of {sent} packets arrived. What is the raw shortfall?",
                        )
                    ),
                    Call("count_missing_packets"),
                    Assistant(
                        (
                            "Missing packets: {result}.",
                            "The test lost {result} packets.",
                        )
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="gap_variation",
            traces=(
                (
                    User(
                        (
                            "The sample log gives arrival times of {arrival_times_ms} ms. How much larger is the longest gap between consecutive arrivals than the shortest gap?",
                            "Use the timestamps {arrival_times_ms} ms to find each consecutive arrival interval. Give the largest interval minus the smallest.",
                        )
                    ),
                    Call("summarize_packet_delay_variation"),
                    Assistant(
                        (
                            "The arrival-gap spread is {result} ms.",
                            "The longest interval exceeds the shortest by {result} ms.",
                        )
                    ),
                ),
            ),
            cases=gap_variation_cases,
        ),
        Task(
            id="duplicates",
            traces=(
                (
                    User(
                        (
                            "Sequence numbers in the received log are {packet_ids}. How many receipts duplicate a number already seen? Count every occurrence after the first.",
                            "Find the number of extra repeat entries in {packet_ids}. For a sequence number appearing three times, count two repeats.",
                        )
                    ),
                    Call("count_duplicate_packet_ids"),
                    Assistant(
                        (
                            "Duplicate receipts: {result}.",
                            "There are {result} repeat entries.",
                        )
                    ),
                ),
            ),
            cases=duplicates_cases,
        ),
    ),
)


SIMULATIONS = {
    "network_packet_loss_percentage": (prepare, resolve),
    "count_missing_packets": (direct_case, resolve_missing),
    "summarize_packet_delay_variation": (direct_case, resolve_gap_variation),
    "count_duplicate_packet_ids": (direct_case, resolve_duplicates),
}
