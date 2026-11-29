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


CATEGORIES = {
    "notebook": "stationery",
    "pen": "stationery",
    "ruler": "stationery",
    "mug": "kitchenware",
    "bottle": "kitchenware",
    "plate": "kitchenware",
    "lamp": "lighting",
    "bulb": "lighting",
    "vase": "decor",
    "clock": "decor",
}


def cases(rng, count):
    for _ in range(count):
        yield {"product": rng.choice(tuple(CATEGORIES))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(product):
    return f"{product}: {CATEGORIES[product]}"


VENDOR_CODES = {
    ("pen", "Oak Supply"): "OAK-114",
    ("pen", "Cedar Goods"): "CED-232",
    ("lamp", "Oak Supply"): "OAK-447",
    ("lamp", "Cedar Goods"): "CED-521",
    ("mug", "Oak Supply"): "OAK-661",
    ("mug", "Juniper Stock"): "JUN-389",
    ("notebook", "Cedar Goods"): "CED-047",
    ("vase", "Juniper Stock"): "JUN-776",
}
SHIPPING_CLASSES = {
    "notebook": "flat parcel",
    "pen": "small parcel",
    "ruler": "long parcel",
    "mug": "fragile parcel",
    "bottle": "standard parcel",
    "plate": "fragile parcel",
    "lamp": "oversize parcel",
    "bulb": "fragile parcel",
    "vase": "fragile parcel",
    "clock": "padded parcel",
}


def cases_category_count(rng, count):
    for _ in range(count):
        categories = tuple(dict.fromkeys(CATEGORIES.values())) + (
            "furniture",
            "hardware",
        )
        yield {"category": rng.choice(categories)}


def resolve_category_count(category):
    return str(sum(group == category for group in CATEGORIES.values()))


def cases_vendor_code(rng, count):
    for _ in range(count):
        product, supplier = rng.choice(tuple(VENDOR_CODES))
        yield {"product": product, "supplier": supplier}


def resolve_vendor_code(product, supplier):
    return VENDOR_CODES[product, supplier]


def cases_sort_key(rng, count):
    for _ in range(count):
        yield {
            "product": rng.choice(
                (
                    "The Desk Lamp",
                    "A Blue Mug",
                    "An Oak Ruler",
                    "Plain Notebook",
                    "The Glass Vase",
                    "Pocket Clock",
                    "An LED Bulb",
                    "Steel Bottle",
                )
            )
        }


def resolve_sort_key(product):
    first, _, rest = product.lower().partition(" ")
    return rest if first in {"a", "an", "the"} and rest else product.lower()


def cases_shipping_class(rng, count):
    for _ in range(count):
        yield {"product": rng.choice(tuple(SHIPPING_CLASSES))}


def resolve_shipping_class(product):
    return SHIPPING_CLASSES[product]


SCHEMA = Schema(
    id="inventory_product_category_lookup",
    tools=(
        Tool(
            id="inventory_product_category_lookup",
            names=(
                "get_product_category",
                "lookup_inventory_category",
                "find_catalog_category",
                "get_item_category",
                "lookup_product_classification",
                "query_sample_category",
                "find_product_category",
                "retrieve_catalog_category",
                "check_inventory_category",
                "read_product_category",
            ),
            descriptions=(
                "Look up a product's category in the sample inventory catalog.",
                "Find a sample catalog product's category by name.",
                "Return the category assigned to a named product in the sample catalog.",
                "Retrieve a product's sample inventory classification.",
                "Query the fixed catalog for an item's category.",
                "Get the catalog category for the specified sample product.",
                "Find how a named item is categorized in the sample inventory.",
                "Report a product's category from the sample catalog.",
                "Read the category associated with an item in the fixed catalog.",
                "Check the sample inventory catalog for a product's category.",
            ),
            parameters=(Parameter(names=("product", "item")),),
        ),
        Tool(
            id="lookup_product_vendor_code",
            names=("lookup_product_vendor_code",),
            descriptions=("Retrieve a supplier's catalog code for a product.",),
            parameters=(
                Parameter(("product",)),
                Parameter(("supplier",)),
            ),
        ),
        Tool(
            id="get_catalog_sort_key",
            names=("get_catalog_sort_key",),
            descriptions=("Get the alphabetical sort key for a product display name.",),
            parameters=(Parameter(("product",)),),
        ),
        Tool(
            id="read_item_shipping_class",
            names=("read_item_shipping_class",),
            descriptions=("Look up the handling class used for shipping a product.",),
            parameters=(Parameter(("product",)),),
        ),
        Tool(
            id="count_products_in_category",
            names=("count_products_in_category",),
            descriptions=("Count items in a category whose name is already known.",),
            parameters=(Parameter(("category",)),),
        ),
    ),
    tasks=(
        Task(
            id="category",
            traces=(
                (
                    User(
                        (
                            "Look up the category of {product} in the sample inventory catalog.",
                            "What category does {product} have in the sample catalog?",
                            "Find the sample inventory catalog category assigned to {product}.",
                            "In the sample catalog, which category contains {product}?",
                            "How is {product} classified in the sample inventory catalog?",
                            "Give me the category recorded for {product} in the sample catalog.",
                            "For {product}, retrieve its classification from the sample inventory catalog.",
                            "Consult the sample catalog and identify the category of {product}.",
                            "What does the sample inventory catalog list as the category for {product}?",
                            "I need the sample catalog's category entry for {product}.",
                            "Which sample inventory category is associated with {product}?",
                            "Report the category under which the sample catalog places {product}.",
                        )
                    ),
                    Call("inventory_product_category_lookup"),
                    Assistant(
                        ("The catalog reports {result}.", "Product category: {result}.")
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="category_count",
            traces=(
                (
                    User(
                        (
                            "How many products are filed under {category} in the sample catalog?",
                            "Give me the number of sample catalog entries in the {category} category, not their names.",
                        )
                    ),
                    Call("count_products_in_category"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_category_count,
        ),
        Task(
            id="vendor_code",
            traces=(
                (
                    User(
                        (
                            "What code does {supplier} use for {product} in the sample vendor catalog?",
                            "Find the supplier-specific catalog code for {product} from {supplier}, not the product category.",
                        )
                    ),
                    Call("lookup_product_vendor_code"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_vendor_code,
        ),
        Task(
            id="sort_key",
            traces=(
                (
                    User(
                        (
                            'What lowercase sort key files the display name "{product}" alphabetically if initial English articles are ignored?',
                            'Give the alphabetical filing key for "{product}": lowercase it and remove any leading A, An, or The.',
                        )
                    ),
                    Call("get_catalog_sort_key"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_sort_key,
        ),
        Task(
            id="shipping_class",
            traces=(
                (
                    User(
                        (
                            "What handling class does the sample shipping table give {product}?",
                            "Read the shipping class assigned to {product}, not its catalog category.",
                        )
                    ),
                    Call("read_item_shipping_class"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=cases_shipping_class,
        ),
    ),
)


SIMULATIONS = {
    "inventory_product_category_lookup": (prepare, resolve),
    "count_products_in_category": (direct_case, resolve_category_count),
    "lookup_product_vendor_code": (direct_case, resolve_vendor_code),
    "get_catalog_sort_key": (direct_case, resolve_sort_key),
    "read_item_shipping_class": (direct_case, resolve_shipping_class),
}
