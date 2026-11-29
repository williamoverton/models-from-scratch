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
        ids = rng.sample([f"FILE-{n}" for n in range(100, 200)], 3)
        sizes = rng.sample(range(1, 1000), 3)
        yield {
            "files": "; ".join(
                f"{identifier}={size} KiB" for identifier, size in zip(ids, sizes)
            )
        }


def prepare(*, task_id, case):
    files = [entry.split("=") for entry in case["files"].split("; ")]
    identifier, _ = max(files, key=lambda entry: int(entry[1].split()[0]))
    return Decision(fields=case, arguments={"file": identifier})


def resolve(file):
    return f"Selected file: {file}"


def _sizes(entries):
    return (
        (name, int(size.removesuffix(" KiB")))
        for name, size in (entry.split("=") for entry in entries.split("; "))
    )


def cases_sum_folder_footprint(rng, count):
    for _ in range(count):
        yield {
            "file_sizes": ", ".join(
                str(rng.randint(1, 500)) for _ in range(rng.randint(2, 6))
            )
        }


def resolve_sum_folder_footprint(file_sizes):
    return f"{sum(map(int, file_sizes.split(', ')))} KiB"


def cases_flag_smallest_attachment(rng, count):
    for case in cases(rng, count):
        yield {"attachments": case["files"]}


def resolve_flag_smallest_attachment(attachments):
    identifier, _ = min(_sizes(attachments), key=lambda entry: entry[1])
    return f"Flagged attachment: {identifier}"


def cases_filter_files_under_limit(rng, count):
    for case in cases(rng, count):
        limit = rng.choice([size for _, size in _sizes(case["files"])] + [1, 1000])
        yield {**case, "size_limit": str(limit)}


def resolve_filter_files_under_limit(files, size_limit):
    return (
        ", ".join(name for name, size in _sizes(files) if size <= int(size_limit))
        or "No files fit"
    )


def cases_estimate_file_transfer_time(rng, count):
    for _ in range(count):
        yield {
            "file_size": str(rng.randint(16, 8192)),
            "bandwidth": str(rng.randint(8, 256)),
        }


def resolve_estimate_file_transfer_time(file_size, bandwidth):
    return f"{Decimal(file_size) / Decimal(bandwidth):.2f} seconds"


SCHEMA = Schema(
    id="files_largest",
    tools=(
        Tool(
            id="files_largest",
            names=(
                "select_file",
                "mark_selected_file",
                "report_selected_file",
                "record_file_selection",
                "identify_selected_file",
                "mark_file_selection",
                "return_selected_file",
                "register_selected_file",
                "report_file_choice",
                "record_selected_file_id",
            ),
            descriptions=(
                "Select a file by ID.",
                "Mark the specified file.",
                "Report the supplied file ID as selected.",
                "Record the selected file identifier.",
                "Mark a file ID as the chosen file.",
                "Identify the specified file as selected.",
                "Return the ID of the selected file.",
                "Register the supplied file selection.",
                "Report which file was selected by ID.",
                "Record a file as the selected choice.",
            ),
            parameters=(Parameter(names=("file", "file_id")),),
        ),
        Tool(
            id="sum_folder_footprint",
            names=("sum_folder_footprint",),
            descriptions=("Add the sizes of all files listed in a folder.",),
            parameters=(Parameter(("file_sizes",)),),
        ),
        Tool(
            id="flag_smallest_attachment",
            names=("flag_smallest_attachment",),
            descriptions=("Flag the smallest attachment in a size listing.",),
            parameters=(Parameter(("attachments",)),),
        ),
        Tool(
            id="filter_files_under_limit",
            names=("filter_files_under_limit",),
            descriptions=("List files whose sizes fit within an upload limit.",),
            parameters=(
                Parameter(("files",)),
                Parameter(("size_limit",)),
            ),
        ),
        Tool(
            id="estimate_file_transfer_time",
            names=("estimate_file_transfer_time",),
            descriptions=("Estimate transfer time for a file at a stated bandwidth.",),
            parameters=(
                Parameter(("file_size",)),
                Parameter(("bandwidth",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="largest",
            traces=(
                (
                    User(
                        (
                            "Files and sizes: {files}. Select the largest file.",
                            "Select the file with the greatest size in {files}.",
                            "Which file is largest among {files}? Select it.",
                            "Choose the biggest file from {files}.",
                            "From the file sizes {files}, select the largest file.",
                            "Identify and select the file with the maximum size: {files}.",
                            "Given {files}, mark the file that takes up the most space.",
                            "Pick the largest file listed in {files}.",
                            "Compare {files} and select the file with the highest size.",
                            "Select the biggest file by size from this list: {files}.",
                            "File sizes are {files}. Which file should be selected as the largest?",
                            "Find the greatest file size in {files} and select its file.",
                        )
                    ),
                    Call("files_largest"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="sum_folder_footprint",
            traces=(
                (
                    User(
                        (
                            "How much space does this folder occupy in total? Its file sizes in KiB are {file_sizes}.",
                            "Add the KiB sizes of the files in this folder: {file_sizes}.",
                        )
                    ),
                    Call("sum_folder_footprint"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_sum_folder_footprint,
        ),
        Task(
            id="flag_smallest_attachment",
            traces=(
                (
                    User(
                        (
                            "Flag the attachment that takes up the least space: {attachments}.",
                            "Here are the attachment IDs and sizes: {attachments}. Mark the smallest attachment.",
                        )
                    ),
                    Call("flag_smallest_attachment"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_flag_smallest_attachment,
        ),
        Task(
            id="filter_files_under_limit",
            traces=(
                (
                    User(
                        (
                            "Which of these files fit a {size_limit} KiB per-file upload cap? Include exact fits. {files}.",
                            "List only files at or below {size_limit} KiB: {files}.",
                        )
                    ),
                    Call("filter_files_under_limit"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_filter_files_under_limit,
        ),
        Task(
            id="estimate_file_transfer_time",
            traces=(
                (
                    User(
                        (
                            "At a steady {bandwidth} KiB/s, how many seconds would it take to move a {file_size} KiB file? Round to two decimals.",
                            "Estimate the transfer duration in seconds for {file_size} KiB at {bandwidth} KiB/s, ignoring overhead and rounding to two decimals.",
                        )
                    ),
                    Call("estimate_file_transfer_time"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_estimate_file_transfer_time,
        ),
    ),
)


SIMULATIONS = {
    "files_largest": (prepare, resolve),
    "sum_folder_footprint": (direct_case, resolve_sum_folder_footprint),
    "flag_smallest_attachment": (direct_case, resolve_flag_smallest_attachment),
    "filter_files_under_limit": (direct_case, resolve_filter_files_under_limit),
    "estimate_file_transfer_time": (direct_case, resolve_estimate_file_transfer_time),
}
