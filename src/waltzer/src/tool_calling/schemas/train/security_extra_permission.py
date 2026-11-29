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
        accounts = rng.sample([f"AC-{n}" for n in range(100, 200)], 3)
        allowed = rng.sample(("read", "write", "export", "deploy"), 2)
        extra = rng.choice(
            [
                permission
                for permission in ("read", "write", "export", "deploy")
                if permission not in allowed
            ]
        )
        flagged = rng.choice(accounts)
        records = []
        for account in accounts:
            permissions = allowed[:] if account != flagged else allowed + [extra]
            rng.shuffle(permissions)
            records.append(f"{account}={'+'.join(permissions)}")
        yield {"allowed": ", ".join(allowed), "accounts": "; ".join(records)}


def prepare(*, task_id, case):
    allowed = set(case["allowed"].split(", "))
    records = [entry.split("=") for entry in case["accounts"].split("; ")]
    (account,) = [
        identifier
        for identifier, permissions in records
        if set(permissions.split("+")) - allowed
    ]
    return Decision(fields=case, arguments={"account": account})


def resolve(account):
    return f"Flagged account: {account}"


_PERMISSION_CATEGORIES = {
    "read": "viewing",
    "write": "editing",
    "export": "reporting",
    "deploy": "publishing",
}
_SAMPLE_ACCOUNT_LABELS = {
    "AC-104": ("read", "export"),
    "AC-118": ("read",),
    "AC-137": ("read", "write", "export"),
    "AC-149": ("read", "write"),
    "AC-163": ("read", "write", "export", "deploy"),
    "AC-185": (),
}


def missing_cases(rng, count):
    labels = tuple(_PERMISSION_CATEGORIES)
    for _ in range(count):
        baseline = rng.sample(labels, rng.randint(1, len(labels)))
        actual = rng.sample(labels, rng.randint(1, len(labels)))
        yield {"baseline": ", ".join(baseline), "actual": ", ".join(actual)}


def resolve_missing(baseline, actual):
    missing = set(baseline.split(", ")) - set(actual.split(", "))
    return ", ".join(sorted(missing)) if missing else "none"


def label_count_cases(rng, count):
    for _ in range(count):
        yield {"account_id": rng.choice(tuple(_SAMPLE_ACCOUNT_LABELS))}


def resolve_label_count(account_id):
    return str(len(_SAMPLE_ACCOUNT_LABELS[account_id]))


def category_cases(rng, count):
    for _ in range(count):
        yield {"permission_label": rng.choice(tuple(_PERMISSION_CATEGORIES))}


def resolve_category(permission_label):
    return _PERMISSION_CATEGORIES[permission_label]


_REVIEW_DATES = {
    "AC-104": "2026-01-20",
    "AC-118": "2026-03-12",
    "AC-137": "2026-05-06",
    "AC-149": "2026-06-18",
    "AC-163": "2026-09-01",
    "AC-185": "2026-10-14",
}


def resolve_review_date(account_id):
    return _REVIEW_DATES[account_id]


SCHEMA = Schema(
    id="security_extra_permission",
    tools=(
        Tool(
            id="security_extra_permission",
            names=(
                "flag_account_permission",
                "mark_excess_access",
                "flag_account",
                "mark_account_for_review",
                "flag_account_by_id",
                "mark_account_access",
                "flag_access_for_review",
                "flag_specified_account",
                "mark_account_by_id",
                "flag_account_for_review",
            ),
            descriptions=(
                "Flag an account by ID.",
                "Mark an account for access review.",
                "Flag the specified account.",
                "Mark an account identified by its ID.",
                "Flag an account for access review.",
                "Mark the supplied account for review.",
                "Flag the given account record.",
                "Mark access for the specified account.",
                "Flag an identified account for review.",
                "Mark the account matching the supplied ID.",
            ),
            parameters=(Parameter(names=("account", "account_id")),),
        ),
        Tool(
            id="count_account_permissions",
            names=("count_account_permissions",),
            descriptions=(
                "Return the number of permission labels on a sample account.",
            ),
            parameters=(Parameter(("account_id",)),),
        ),
        Tool(
            id="list_missing_baseline_permissions",
            names=("list_missing_baseline_permissions",),
            descriptions=("List baseline permissions missing from a supplied set.",),
            parameters=(Parameter(("baseline",)), Parameter(("actual",))),
        ),
        Tool(
            id="get_account_review_date",
            names=("get_account_review_date",),
            descriptions=(
                "Return the last scheduled review date on a sample account.",
            ),
            parameters=(Parameter(("account_id",)),),
        ),
        Tool(
            id="lookup_permission_category",
            names=("lookup_permission_category",),
            descriptions=("Return a sample permission label's catalog category.",),
            parameters=(Parameter(("permission_label",)),),
        ),
    ),
    tasks=(
        Task(
            id="extra",
            traces=(
                (
                    User(
                        (
                            "Allowed permissions: {allowed}. Accounts (permissions joined by +): {accounts}. Flag the account with any permission outside the allowed list.",
                            "Flag the account with an extra permission; allowed: {allowed}; account permissions: {accounts}. A + separates permissions.",
                            "Allowed: {allowed}. In {accounts}, + joins permissions; flag the account with a permission not allowed.",
                            "Compare {accounts} against {allowed}; permissions are + separated. Flag the account with excess access.",
                            "Using {allowed} as the allowed list, flag the account in {accounts} that has an extra + separated permission.",
                            "Flag the account whose permissions exceed {allowed}: {accounts}. Each + separates permissions.",
                            "Check {accounts} for a permission outside {allowed}; + joins each account's permissions. Flag that account.",
                            "In {accounts}, permissions are separated by +. With {allowed} allowed, flag the account holding an additional permission.",
                            "Which account in {accounts} has a permission not in {allowed}? Permissions use + as a separator; flag it.",
                            "Audit {accounts} against the allowed permissions {allowed}, splitting permissions on +; flag the account with an extra.",
                            "The permitted list is {allowed}; account permissions in {accounts} are + joined. Flag the account violating the list.",
                            "Flag the account with excess permissions in {accounts}, where + separates permissions and {allowed} is the allowed list.",
                        )
                    ),
                    Call("security_extra_permission"),
                    Assistant(("{result}.", "{result}.")),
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
                            "The sample baseline is {baseline}; the account has {actual}. Which baseline labels are absent from the account?",
                            "Compare expected labels ({baseline}) with recorded labels ({actual}). List only expected labels that are missing.",
                        )
                    ),
                    Call("list_missing_baseline_permissions"),
                    Assistant(
                        (
                            "Missing labels: {result}.",
                            "Absent from the account: {result}.",
                        )
                    ),
                ),
            ),
            cases=missing_cases,
        ),
        Task(
            id="label_count",
            traces=(
                (
                    User(
                        (
                            "How many permission labels does fictional account {account_id} have? Just the count.",
                            "Give me the number of labels attached to {account_id} in the sample permissions register.",
                        )
                    ),
                    Call("count_account_permissions"),
                    Assistant(
                        ("Label count: {result}.", "Number of labels: {result}.")
                    ),
                ),
            ),
            cases=label_count_cases,
        ),
        Task(
            id="category",
            traces=(
                (
                    User(
                        (
                            "Under which heading does the sample catalog file the {permission_label} label?",
                            "Find the catalog category for the fictional permission label {permission_label}.",
                        )
                    ),
                    Call("lookup_permission_category"),
                    Assistant(
                        ("Category: {result}.", "The label is filed under {result}.")
                    ),
                ),
            ),
            cases=category_cases,
        ),
        Task(
            id="review_date",
            traces=(
                (
                    User(
                        (
                            "What is the most recent scheduled review date for fictional account {account_id}?",
                            "Look up the date of the last scheduled review for {account_id} in the sample permissions register.",
                        )
                    ),
                    Call("get_account_review_date"),
                    Assistant(
                        (
                            "Last scheduled review: {result}.",
                            "The register gives {result} as the last review date.",
                        )
                    ),
                ),
            ),
            cases=label_count_cases,
        ),
    ),
)


SIMULATIONS = {
    "security_extra_permission": (prepare, resolve),
    "list_missing_baseline_permissions": (direct_case, resolve_missing),
    "count_account_permissions": (direct_case, resolve_label_count),
    "lookup_permission_category": (direct_case, resolve_category),
    "get_account_review_date": (direct_case, resolve_review_date),
}
