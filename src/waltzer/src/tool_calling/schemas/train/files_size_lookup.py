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


SIZES = {"report.csv": 128, "image.png": 640, "notes.txt": 12, "archive.zip": 2048}


def cases(rng, count):
    for _ in range(count):
        yield {"file": rng.choice(tuple(SIZES))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(file):
    return f"{file}: {SIZES[file]} KiB"


MEDIA_TYPES = {
    "report.csv": "text/csv",
    "image.png": "image/png",
    "notes.txt": "text/plain",
    "archive.zip": "application/zip",
}
UPLOAD_LIMITS = {"csv": 512, "png": 4096, "txt": 256, "zip": 8192}


def cases_check_sample_filename(rng, count):
    for _ in range(count):
        filename = rng.choice(tuple(SIZES))
        stem, ext = filename.split(".")
        yield {
            "filename": rng.choice(
                (filename, f"{stem}s.{ext}", f"{stem.title()}.{ext}")
            )
        }


def resolve_check_sample_filename(filename):
    return "Yes" if filename in SIZES else "No"


def cases_read_registry_media_type(rng, count):
    for case in cases(rng, count):
        yield {"filename": case["file"]}


def resolve_read_registry_media_type(filename):
    return MEDIA_TYPES[filename]


def cases_read_file_size_ceiling(rng, count):
    for _ in range(count):
        yield {"extension": rng.choice(tuple(UPLOAD_LIMITS))}


def resolve_read_file_size_ceiling(extension):
    return f"{UPLOAD_LIMITS[extension]} KiB"


def cases_count_registry_entries_by_extension(rng, count):
    extensions = tuple(UPLOAD_LIMITS) + ("jpg", "json", "md")
    for _ in range(count):
        yield {"extension": rng.choice(extensions)}


def resolve_count_registry_entries_by_extension(extension):
    return str(sum(name.endswith(f".{extension}") for name in SIZES))


SCHEMA = Schema(
    id="files_size_lookup",
    tools=(
        Tool(
            id="files_size_lookup",
            names=(
                "get_file_size",
                "lookup_sample_file_size",
                "find_sample_file_size",
                "retrieve_sample_file_size",
                "get_sample_size_in_kib",
                "lookup_file_size_in_kib",
                "read_sample_file_size",
                "get_registered_file_size",
                "find_registered_file_size",
                "retrieve_file_size_in_kib",
            ),
            descriptions=(
                "Look up a sample file's size.",
                "Retrieve a sample file size in KiB.",
                "Find the size in KiB of a named file in the sample registry.",
                "Return the registered sample size for a file.",
                "Look up a file name in the sample size table.",
                "Get the sample file's size in kibibytes.",
                "Retrieve the KiB size associated with a sample file name.",
                "Read the size of a file from the sample registry.",
                "Find a named sample file's registered size in KiB.",
                "Return the sample registry's file size in KiB.",
            ),
            parameters=(Parameter(names=("file", "file_name")),),
        ),
        Tool(
            id="read_registry_media_type",
            names=("read_registry_media_type",),
            descriptions=("Look up the media type recorded for a sample file.",),
            parameters=(Parameter(("filename",)),),
        ),
        Tool(
            id="check_sample_filename",
            names=("check_sample_filename",),
            descriptions=("Check whether a filename appears in the sample registry.",),
            parameters=(Parameter(("filename",)),),
        ),
        Tool(
            id="read_file_size_ceiling",
            names=("read_file_size_ceiling",),
            descriptions=("Look up the allowed upload size for an extension.",),
            parameters=(Parameter(("extension",)),),
        ),
        Tool(
            id="count_registry_entries_by_extension",
            names=("count_registry_entries_by_extension",),
            descriptions=("Count sample files with a given extension.",),
            parameters=(Parameter(("extension",)),),
        ),
    ),
    tasks=(
        Task(
            id="size",
            traces=(
                (
                    User(
                        (
                            "What is the size of {file} in the sample file registry?",
                            "Look up the sample size of {file}.",
                            "Find the registered sample size of {file}.",
                            "How large is {file} according to the sample file registry?",
                            "Retrieve the size of {file} from the sample registry.",
                            "What's the sample registry's size entry for {file}?",
                            "Check the sample file size listed for {file}.",
                            "Give me the sample size recorded for {file}.",
                            "Read the size of {file} in the sample file table.",
                            "In the sample registry, what size is assigned to {file}?",
                            "Find the sample file registry entry for the size of {file}.",
                            "Report the registered sample size for file {file}.",
                        )
                    ),
                    Call("files_size_lookup"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="check_sample_filename",
            traces=(
                (
                    User(
                        (
                            "Is `{filename}` registered under that exact filename in the sample catalog? Answer yes or no.",
                            "Does the sample registry contain the exact name `{filename}`? I only need yes or no, not its size.",
                        )
                    ),
                    Call("check_sample_filename"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_check_sample_filename,
        ),
        Task(
            id="read_registry_media_type",
            traces=(
                (
                    User(
                        (
                            "What MIME type is recorded for {filename} in the sample registry?",
                            "Give me the stored media type of {filename}, not the file size.",
                        )
                    ),
                    Call("read_registry_media_type"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_read_registry_media_type,
        ),
        Task(
            id="read_file_size_ceiling",
            traces=(
                (
                    User(
                        (
                            "What is the maximum allowed upload size for .{extension} in the sample upload policy?",
                            "Give me the sample policy’s size cap for files with the .{extension} extension.",
                        )
                    ),
                    Call("read_file_size_ceiling"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_read_file_size_ceiling,
        ),
        Task(
            id="count_registry_entries_by_extension",
            traces=(
                (
                    User(
                        (
                            "How many sample registry entries end in .{extension}?",
                            "Count the registered sample files with the .{extension} extension; do not list them.",
                        )
                    ),
                    Call("count_registry_entries_by_extension"),
                    Assistant(("{result}",)),
                ),
            ),
            cases=cases_count_registry_entries_by_extension,
        ),
    ),
)


SIMULATIONS = {
    "files_size_lookup": (prepare, resolve),
    "check_sample_filename": (direct_case, resolve_check_sample_filename),
    "read_registry_media_type": (direct_case, resolve_read_registry_media_type),
    "read_file_size_ceiling": (direct_case, resolve_read_file_size_ceiling),
    "count_registry_entries_by_extension": (
        direct_case,
        resolve_count_registry_entries_by_extension,
    ),
}
