"""Independent paired probes for held-out evaluation only."""


def services():
    """Yield related lookup descriptions, corresponding requests and a shared argument."""
    yield from _SERVICES


def deductions():
    """Yield two readings of each problem differing in one premise."""
    for problem, left, right, answer in _DEDUCTIONS:
        yield problem.format(left), answer, problem.format(right), not answer


_SERVICES = (
    (
        "Reports the departure pier for a ferry crossing by sailing code.",
        "Gives the expected arrival time for a ferry crossing by sailing code.",
        "Which pier do I board at for sailing FK28?",
        "When should ferry FK28 reach the other side?",
        "FK28",
    ),
    (
        "Finds the year a museum acquired an object by accession number.",
        "Identifies the main material of a museum object by accession number.",
        "What year did M417 enter the museum collection?",
        "What is museum piece M417 mostly made of?",
        "M417",
    ),
    (
        "Shows the current water temperature at a named buoy.",
        "Reports the latest wave height at a named buoy.",
        "How warm is the sea at the Brindle buoy right now?",
        "How tall are the waves around the Brindle buoy at the moment?",
        "Brindle",
    ),
    (
        "Gives the seating capacity of a screening room by name.",
        "Checks whether a named screening room has step-free access.",
        "How many people can sit in the Larkspur cinema room?",
        "Can I get into the Larkspur screening room without using stairs?",
        "Larkspur",
    ),
    (
        "Looks up the country of origin of a coffee lot by code.",
        "Finds the roasting date of a coffee lot by code.",
        "In which country were the beans in lot CF62 grown?",
        "When did batch CF62 go through the coffee roaster?",
        "CF62",
    ),
    (
        "Lists the total distance of a named walking route.",
        "Gives the cumulative uphill climb for a walking route by name.",
        "How long is the whole Kestrel trail in miles?",
        "How much elevation would I gain in total hiking the Kestrel trail?",
        "Kestrel",
    ),
    (
        "Finds the shelf location of a library copy by barcode.",
        "Checks whether a library copy is currently on loan by barcode.",
        "Where is library copy B809 normally shelved?",
        "Does someone have library copy B809 checked out right now?",
        "B809",
    ),
    (
        "Reports the entry fee for a race by event code.",
        "Returns the registration deadline for a race by event code.",
        "What does it cost to enter race RN53?",
        "When do signups close for race RN53?",
        "RN53",
    ),
    (
        "Gives the recommended needle size for a yarn by product code.",
        "Finds the length of yarn per ball by product code.",
        "What size knitting needles does the label on Y732 suggest?",
        "How many metres do I get in a ball of Y732?",
        "Y732",
    ),
    (
        "Shows the number of bikes ready to hire at a named station.",
        "Shows the number of empty return docks at a named bike station.",
        "How many bikes could I rent at Westmill right now?",
        "How many free spots are there to drop off bikes at Westmill?",
        "Westmill",
    ),
    (
        "Identifies the publisher of a board game edition by catalogue code.",
        "Gives the maximum player count for a board game edition by catalogue code.",
        "Which company put out board game edition G485?",
        "What's the largest group that can play game G485 together?",
        "G485",
    ),
    (
        "Finds the scheduled start time of a workshop by session code.",
        "Identifies the building hosting a workshop by session code.",
        "What time does workshop WX16 kick off?",
        "Which building should I head to for workshop WX16?",
        "WX16",
    ),
    (
        "Gives the current depth of snow at a named ski area.",
        "Reports the number of lifts running at a named ski area.",
        "How deep is the snow cover at Frostvale today?",
        "How many ski lifts are in service at Frostvale now?",
        "Frostvale",
    ),
    (
        "Checks whether a paint colour comes in a matt finish by shade code.",
        "Finds the official colour name for a paint shade code.",
        "Can I buy paint P238 with a flat, non-glossy finish?",
        "What does the paint maker call shade P238?",
        "P238",
    ),
    (
        "Reports the latest soil moisture reading in a greenhouse by name.",
        "Reports the latest air humidity reading in a greenhouse by name.",
        "How wet is the soil in the Fernbank greenhouse right now?",
        "How humid is the air inside the Fernbank greenhouse now?",
        "Fernbank",
    ),
    (
        "Finds the runtime of a podcast episode by episode code.",
        "Retrieves the original release date of a podcast episode by episode code.",
        "How long would it take to listen to episode EP94 at normal speed?",
        "When did podcast episode EP94 originally come out?",
        "EP94",
    ),
    (
        "Gives the nightly rate for a named cabin.",
        "Checks whether dogs are allowed in a named cabin.",
        "What does a night in the Pineholt cabin cost?",
        "Could I bring my dog along if I stayed in the Pineholt cabin?",
        "Pineholt",
    ),
    (
        "Finds the focal length of a prime lens by model code.",
        "Gives the filter thread diameter of a camera lens by model code.",
        "What focal length is the LX72 prime lens?",
        "What size screw-on filter fits the LX72 lens?",
        "LX72",
    ),
    (
        "Identifies the home ground of a named cricket club.",
        "Gives the current league position of a named cricket club.",
        "Where does the Ashmere cricket club play its home matches?",
        "What spot does Ashmere hold in the cricket standings?",
        "Ashmere",
    ),
    (
        "Looks up the date a kiln batch was fired by batch code.",
        "Finds the highest temperature reached during a kiln firing by batch code.",
        "On what day did pottery batch K361 go through the kiln?",
        "How hot did the kiln get at its peak for batch K361?",
        "K361",
    ),
    (
        "Gives today's closing time for a named public pool.",
        "Reports the length of a swimming lane at a named public pool.",
        "When does the Brookfen pool shut today?",
        "How far is one length at the Brookfen pool?",
        "Brookfen",
    ),
    (
        "Identifies the variety of apple planted in an orchard block by block code.",
        "Finds the year the trees in an orchard block were planted by block code.",
        "What kind of apples grow in orchard block OR57?",
        "What year did the trees go into the ground in orchard block OR57?",
        "OR57",
    ),
    (
        "Reports whether a named mountain pass is open to traffic.",
        "Gives the elevation above sea level of a named mountain pass.",
        "Can cars get through Dunrock Pass at the moment?",
        "How high above the sea is Dunrock Pass?",
        "Dunrock",
    ),
    (
        "Finds the fabric width of a cloth by stock code.",
        "Gives the price per metre of a cloth by stock code.",
        "How wide is fabric TX83 from edge to edge?",
        "What would a metre of fabric TX83 cost me?",
        "TX83",
    ),
    (
        "Gives the radio frequency of a local station by call sign.",
        "Identifies the programme currently airing on a station by call sign.",
        "Where on the radio dial can I find WZPQ?",
        "Which show is on WZPQ right now?",
        "WZPQ",
    ),
    (
        "Returns the expected germination time for a seed packet by item code.",
        "Gives the recommended sowing depth for a seed packet by item code.",
        "How long should the seeds from packet S614 take to sprout?",
        "How far below the surface should I plant the seeds in packet S614?",
        "S614",
    ),
    (
        "Finds the number of unoccupied spaces in a named car park.",
        "Reports the vehicle height limit for a named car park.",
        "How many places are left to park at Millgate right now?",
        "What's the tallest van allowed into the Millgate car park?",
        "Millgate",
    ),
    (
        "Identifies the source language of a translated edition by edition code.",
        "Identifies the target language of a translated edition by edition code.",
        "Which language did the translator work from for edition V927?",
        "Which language was edition V927 translated into?",
        "V927",
    ),
    (
        "Looks up the wheel diameter of a bicycle model by model code.",
        "Reports the weight of a bicycle model by model code.",
        "What size wheels come on the BX46 bike?",
        "How heavy is the BX46 bicycle?",
        "BX46",
    ),
    (
        "Gives the next predicted high tide time for a named harbour.",
        "Finds the time of the next predicted low tide for a named harbour.",
        "When will the water next be at its highest in Saltwick harbour?",
        "When will the tide next be all the way out at Saltwick harbour?",
        "Saltwick",
    ),
    (
        "Finds the print run of a poster edition by catalogue number.",
        "Identifies the printing process used for a poster edition by catalogue number.",
        "How many copies of poster A572 were printed?",
        "Which printing technique did the studio use for poster A572?",
        "A572",
    ),
    (
        "Reports the length of the current queue at a named theme park ride in people.",
        "Gives the estimated wait in minutes for a named theme park ride.",
        "How many people are in line for Cloudspin right now?",
        "How long would I have to wait to get on Cloudspin right now?",
        "Cloudspin",
    ),
)


_DEDUCTIONS = (
    # Possession and transfers
    (
        (
            "Nell holds a shell and Kit holds a stone. They {} what they are holding. "
            "Does Nell now have the stone?"
        ),
        "trade", "keep", True,
    ),
    (
        (
            "The only compass is in the bag carried by the guide. The guide hands the bag, "
            "contents and all, to the {}. Does the cook now have the compass?"
        ),
        "porter", "cook", False,
    ),
    (
        (
            "A fox and an owl each get one of two prizes, a bell and a ribbon. "
            "The {} gets the ribbon. Did the owl get the bell?"
        ),
        "owl", "fox", False,
    ),
    (
        (
            "The band lends its only drum to the choir. The choir then {}. "
            "Is the drum back with the band?"
        ),
        "hands it back", "keeps it for rehearsal", True,
    ),
    (
        (
            "One of the twins has the kite and the other has the spool. "
            "The twin in stripes has no {}. Does the twin in stripes have the kite?"
        ),
        "spool", "kite", True,
    ),
    (
        (
            "The winner takes the cup and the runner-up gets a plate. "
            "The team in purple finished as {}. Did the purple team get the cup?"
        ),
        "runner-up", "winner", False,
    ),
    (
        (
            "Pip puts a pin in a pouch and a coin in a tin. Pip gives Bo the {} "
            "and keeps the other container. Was the coin passed to Bo?"
        ),
        "pouch", "tin", False,
    ),
    (
        (
            "The baker gives the only loaf to the scout, who passes it on to the painter. "
            "The painter gives it back to the {}. Is the loaf with the scout now?"
        ),
        "scout", "baker", True,
    ),
    # Space and containment
    (
        (
            "The gate is due {} of the barn. The well is halfway along the straight "
            "line from the barn to the gate. Is the well east of the barn?"
        ),
        "east", "west", True,
    ),
    (
        (
            "There are two drawers, one above the other. Socks go in the {} drawer "
            "and gloves in the other. Are the gloves above the socks?"
        ),
        "upper", "lower", False,
    ),
    (
        (
            "A bead is sealed in a jar. The jar rests {} a closed crate. "
            "Is the bead inside the crate?"
        ),
        "beside", "inside", False,
    ),
    (
        (
            "On a straight path, the bench lies between the fountain and the oak. "
            "You start at the {} and head straight for the oak. "
            "Will you pass the bench before reaching the oak?"
        ),
        "fountain", "midpoint between the bench and the oak", True,
    ),
    (
        (
            "The desk stands against the {} wall of a square room. A clock hangs "
            "directly above the desk. Is the clock on the north wall?"
        ),
        "north", "south", True,
    ),
    (
        "Facing north, I turn a quarter turn to my {}. Am I facing west?",
        "right", "left", False,
    ),
    (
        (
            "In a row of three seats, the cat is in the middle and the dog sits on the {}. "
            "The rabbit takes the remaining seat. Is the rabbit to the right of the cat?"
        ),
        "left", "right", True,
    ),
    (
        (
            "A stream divides the field into two banks. The tent and the cart are on "
            "the same bank. The cart and the fire are on {}. Is the tent on the fire's bank?"
        ),
        "opposite banks", "the same bank", False,
    ),
    # Precedence
    (
        (
            "The horn sounded {} the gates opened. The lights came on at the sound "
            "of the horn and stayed on. Were the lights already on when the gates opened?"
        ),
        "after", "before", False,
    ),
    (
        (
            "The dance and the reading are on either side of the interval. "
            "The reading is {} the interval. Does the dance come earlier than the reading?"
        ),
        "after", "before", True,
    ),
    (
        (
            "The clay mask dried at the same time the bowl went into the kiln. "
            "The bowl went in {} lunch. Was the mask dry by lunchtime?"
        ),
        "before", "after", True,
    ),
    (
        (
            "The ferry left at dawn and came back at dusk. The parade began {} dawn. "
            "Had the ferry already left when the parade began?"
        ),
        "just before", "just after", False,
    ),
    (
        (
            "The blue sled finished ahead of the gold sled. The green sled tied with "
            "the {} sled. Did green finish ahead of gold?"
        ),
        "gold", "blue", False,
    ),
    (
        (
            "A meal has just three courses. Soup comes between salad and pie. "
            "Pie is served {} soup. Does salad open the meal?"
        ),
        "after", "before", True,
    ),
    (
        (
            "The printer finished while the kettle was boiling. The bell rang {}. "
            "Did the bell ring before the printer finished?"
        ),
        "before the kettle started boiling", "after the kettle stopped boiling", True,
    ),
    (
        (
            "The last two acts are a duet and a solo. The {} closes the show. "
            "Does the solo immediately precede the duet?"
        ),
        "solo", "duet", False,
    ),
    # State changes
    (
        (
            "Each tap switches the lamp between lit and dark. It starts {} and gets "
            "a single tap. Is it lit now?"
        ),
        "dark", "lit", True,
    ),
    (
        (
            "A green card and a white card lie face up. I turn the {} card face down. "
            "Is the white card still face up?"
        ),
        "white", "green", False,
    ),
    (
        (
            "The jar starts empty. A marble goes in, then a button. Only the {} "
            "is taken out. Is there still a marble in the jar?"
        ),
        "button", "marble", True,
    ),
    (
        (
            "A board shows a star. Each push replaces a star with a moon or a moon "
            "with a star. I push once, then {}. Is a moon showing?"
        ),
        "push again", "leave it alone", False,
    ),
    (
        (
            "Both shutters were closed at sunrise. At noon only the {} shutter was opened. "
            "Was the east shutter closed just after that?"
        ),
        "east", "west", False,
    ),
    (
        (
            "A stamp prints in the colour of the last pad it touched. I touch it to red, "
            "then blue, then {}. Will the next mark be red?"
        ),
        "red", "blue", True,
    ),
    (
        (
            "A sign has OPEN on one side and CLOSED on the other. It shows OPEN. "
            "The clerk {} turn it over. Does the sign still show OPEN?"
        ),
        "does not", "does", True,
    ),
    (
        (
            "A tray holds only a cup. I lift the cup, wipe the tray and put the cup "
            "{}. Is the tray empty now?"
        ),
        "back on the tray", "on a separate shelf", False,
    ),
    # Comparison
    (
        (
            "The pine is taller than the birch. The ash is the same height as the {}. "
            "Is the ash shorter than the pine?"
        ),
        "pine", "birch", False,
    ),
    (
        (
            "On a balance scale the heavier pan hangs lower. The pan with the pear "
            "sits {} the pan with the plum. Is the plum heavier?"
        ),
        "above", "below", True,
    ),
    (
        (
            "Two ribbons are equally long. I trim a piece off only the {} one. "
            "Is the blue ribbon now longer than the pink one?"
        ),
        "pink", "blue", True,
    ),
    (
        (
            "The pottery bowl costs more than the glass bowl. The metal bowl costs "
            "the same as the {} bowl. Is metal more expensive than glass?"
        ),
        "glass", "pottery", False,
    ),
    (
        (
            "The two paths have different lengths. The coastal path is not the {} one. "
            "Is the inland path shorter than the coastal path?"
        ),
        "shorter", "longer", True,
    ),
    (
        (
            "The red rope is longer than the black rope but shorter than the white rope. "
            "I pack the {} rope of the three. Did I pack the black rope?"
        ),
        "longest", "shortest", False,
    ),
    (
        (
            "In this contest a lower score wins. The otters scored {} than the seals. "
            "Did the otters beat the seals?"
        ),
        "more", "less", False,
    ),
    (
        (
            "The attic and cellar are at different temperatures. The kitchen is warmer "
            "than the cellar but cooler than the attic. A sensor is in the {} of the "
            "three rooms. Is it somewhere warmer than the kitchen?"
        ),
        "warmest", "coldest", True,
    ),
    # Conditional rules
    (
        (
            "At this fair a striped ticket earns a badge and a plain one earns only "
            "a sticker. My ticket is {}. Do I get a badge?"
        ),
        "striped", "plain", True,
    ),
    (
        (
            "The fountain runs exactly when both switches are up. The brass switch "
            "is up and the silver one is {}. Is the fountain running?"
        ),
        "down", "up", False,
    ),
    (
        (
            "All wool hats go on the high shelf. Every cotton hat goes on the low shelf. "
            "The spotted hat is made entirely of {}. Does it go on the high shelf?"
        ),
        "cotton", "wool", False,
    ),
    (
        (
            "A round token wins a turn unless it has a hole. My round token {} a hole. "
            "Does my token win a turn?"
        ),
        "does not have", "has", True,
    ),
    (
        (
            "If the flag is raised, practice is outdoors. Otherwise practice is indoors. "
            "The flag is {}. Will practice be indoors?"
        ),
        "raised", "lowered", False,
    ),
    (
        (
            "The chime rings if either door is open and stays silent if both are shut. "
            "The front door is shut. The back door is {}. Will the chime ring?"
        ),
        "open", "shut", True,
    ),
    (
        (
            "A square tile sends the piece left and a triangle sends it right. "
            "Going left leads to the pond, going right to the mill. "
            "The piece lands on a {}. Is it headed for the pond?"
        ),
        "square", "triangle", True,
    ),
    (
        (
            "At the picnic, anyone bringing a dish eats free. Everyone else pays. "
            "The drummer {} a dish. Does the drummer have to pay?"
        ),
        "brings", "does not bring", False,
    ),
)
