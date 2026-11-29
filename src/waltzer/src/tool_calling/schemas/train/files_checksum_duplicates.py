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
        checksums = rng.sample([f"{n:04x}" for n in range(256)], 2)
        records = [
            (ids[0], checksums[0]),
            (ids[1], checksums[0]),
            (ids[2], checksums[1]),
        ]
        rng.shuffle(records)
        yield {
            "files": "; ".join(
                f"{identifier}={checksum}" for identifier, checksum in records
            )
        }


def prepare(*, task_id, case):
    records = [entry.split("=") for entry in case["files"].split("; ")]
    duplicates = sorted(
        identifier
        for identifier, checksum in records
        if sum(other == checksum for _, other in records) == 2
    )
    return Decision(
        fields=case, arguments={"file_a": duplicates[0], "file_b": duplicates[1]}
    )


def resolve(file_a, file_b):
    return f"Marked duplicates: {file_a}, {file_b}"


_DIGEST_LENGTHS = {"MD5": 32, "SHA-1": 40, "SHA-256": 64}


def _digest_cases(rng, count):
    for _ in range(count):
        yield {
            "file_id": f"FILE-{rng.randint(100, 199)}",
            "checksum": f"{rng.randrange(65536):04x}",
        }


def _length_cases(rng, count):
    for _ in range(count):
        algorithm = rng.choice(tuple(_DIGEST_LENGTHS))
        length = _DIGEST_LENGTHS[algorithm] + rng.choice((-2, 0, 0, 2))
        yield {
            "checksum": "".join(rng.choices("0123456789abcdef", k=length)),
            "algorithm": algorithm,
        }


def _filename_cases(rng, count):
    for _ in range(count):
        names = rng.sample(
            ("minutes.txt", "summary.md", "draft.pdf", "inventory.csv", "notes.txt"), 3
        )
        paths = [
            f"{folder}/{name}"
            for folder, name in zip(("inbox", "archive", "review"), names)
        ]
        for folder, name in zip(
            ("export", "history"), rng.sample(names, rng.randint(0, 2))
        ):
            paths.append(f"{folder}/{name.upper()}")
        rng.shuffle(paths)
        yield {"filenames": "; ".join(paths)}


def _version_cases(rng, count):
    for _ in range(count):
        older, newer = rng.sample(range(100, 200), 2)
        yield {"older_id": f"FILE-{older}", "newer_id": f"FILE-{newer}"}


def _attach_reference_digest(file_id, checksum):
    return f"Expected checksum for {file_id}: {checksum}"


def _verify_digest_length(checksum, algorithm):
    actual, expected = len(checksum), _DIGEST_LENGTHS[algorithm]
    if actual == expected:
        return f"Expected length: {expected} characters"
    return f"Wrong length: {actual} characters (expected {expected})"


def _find_filename_clashes(filenames):
    groups = {}
    for path in filenames.split("; "):
        groups.setdefault(path.rsplit("/", 1)[-1].casefold(), []).append(path)
    clashes = [", ".join(paths) for paths in groups.values() if len(paths) > 1]
    return "; ".join(clashes) if clashes else "No filename clashes"


def _label_shared_file_version(older_id, newer_id):
    return f"Linked versions: {older_id} → {newer_id}"


SCHEMA = Schema(
    id="files_checksum_duplicates",
    tools=(
        Tool(
            id="files_checksum_duplicates",
            names=(
                "mark_duplicate_files",
                "flag_duplicate_pair",
                "record_duplicate_files",
                "mark_file_pair_duplicates",
                "report_duplicate_pair",
                "flag_file_duplicates",
                "identify_duplicate_file_pair",
                "register_duplicate_pair",
                "record_matching_files",
                "mark_files_as_duplicates",
            ),
            descriptions=(
                "Mark two file IDs as duplicates.",
                "Flag a specified pair of files.",
                "Record the two supplied file IDs as duplicates.",
                "Report the specified duplicate file pair.",
                "Mark a pair of file identifiers as duplicates.",
                "Flag two named files as a duplicate pair.",
                "Register the supplied pair of duplicate file IDs.",
                "Identify two specified file IDs as duplicates.",
                "Record a duplicate relationship between the two supplied files.",
                "Return the two file IDs marked as duplicates.",
            ),
            parameters=(
                Parameter(names=("file_a", "first_file_id")),
                Parameter(names=("file_b", "second_file_id")),
            ),
        ),
        Tool(
            id="verify_digest_length",
            names=("verify_digest_length",),
            descriptions=(
                "Check whether a digest has the expected number of characters.",
            ),
            parameters=(
                Parameter(("checksum",)),
                Parameter(("algorithm",)),
            ),
        ),
        Tool(
            id="find_filename_clashes",
            names=("find_filename_clashes",),
            descriptions=("Report files whose normalized basenames are identical.",),
            parameters=(Parameter(("filenames",)),),
        ),
        Tool(
            id="attach_reference_digest",
            names=("attach_reference_digest",),
            descriptions=("Store the expected checksum for one file.",),
            parameters=(
                Parameter(("file_id",)),
                Parameter(("checksum",)),
            ),
        ),
        Tool(
            id="label_shared_file_version",
            names=("label_shared_file_version",),
            descriptions=("Link two file records as versions of the same document.",),
            parameters=(
                Parameter(("older_id",)),
                Parameter(("newer_id",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="duplicates",
            traces=(
                (
                    User(
                        (
                            "File IDs and checksums: {files}. Mark the pair with matching checksums as duplicates; pass the IDs in alphabetical order.",
                            "Mark the two files with equal checksums in {files}; list their IDs alphabetically.",
                            "From {files}, mark the matching-checksum pair as duplicates, passing their IDs alphabetically.",
                            "Identify the two files sharing a checksum in {files} and mark them as duplicates, with IDs in alphabetical order.",
                            "Which files in {files} have equal checksums? Mark them as duplicates and order their IDs alphabetically.",
                            "Use {files} to find and flag the duplicate pair by checksum; supply the file IDs in alphabetical order.",
                            "Mark as duplicates the files with the same checksum in {files}, listing their IDs alphabetically.",
                            "Compare checksums in {files}; flag the matching pair and pass the IDs in alphabetical order.",
                            "Given {files}, select the two IDs with identical checksums as duplicates, ordered alphabetically.",
                            "Find the duplicate files in {files} by matching checksums, and mark them using alphabetical ID order.",
                            "File checksum records: {files}. Mark the equal-checksum pair as duplicates, with the alphabetically first ID first.",
                            "Flag the two matching-checksum files from {files} as duplicates; provide their IDs in alphabetical order.",
                        )
                    ),
                    Call("files_checksum_duplicates"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="attach_reference_digest",
            traces=(
                (
                    User(
                        (
                            "Record {checksum} from the manifest as the expected checksum for {file_id}. Don’t mark any files as duplicates.",
                            "For the sample record {file_id}, save {checksum} as the reference checksum and confirm the association only.",
                        )
                    ),
                    Call("attach_reference_digest"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_digest_cases,
        ),
        Task(
            id="verify_digest_length",
            traces=(
                (
                    User(
                        (
                            "Is {checksum} the correct character length for a hexadecimal {algorithm} digest? Check length only.",
                            "Check the number of characters in {checksum} against the standard length of a hex {algorithm} value.",
                        )
                    ),
                    Call("verify_digest_length"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_length_cases,
        ),
        Task(
            id="find_filename_clashes",
            traces=(
                (
                    User(
                        (
                            "Which paths in {filenames} share a filename when folders and case are ignored? Group any clashes.",
                            "Compare just the names after the last slash in {filenames}, ignoring case. Report only groups with repeated names.",
                        )
                    ),
                    Call("find_filename_clashes"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_filename_cases,
        ),
        Task(
            id="label_shared_file_version",
            traces=(
                (
                    User(
                        (
                            "In the demo register, link revision {older_id} to its newer revision {newer_id} as versions of one document, not duplicate files.",
                            "Record a simulated version chain for one document: earlier file {older_id}, later file {newer_id}.",
                        )
                    ),
                    Call("label_shared_file_version"),
                    Assistant(("{result}", "Result: {result}")),
                ),
            ),
            cases=_version_cases,
        ),
    ),
)


SIMULATIONS = {
    "files_checksum_duplicates": (prepare, resolve),
    "attach_reference_digest": (direct_case, _attach_reference_digest),
    "verify_digest_length": (direct_case, _verify_digest_length),
    "find_filename_clashes": (direct_case, _find_filename_clashes),
    "label_shared_file_version": (direct_case, _label_shared_file_version),
}
