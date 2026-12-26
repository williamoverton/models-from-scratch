"""Independent language confirmation set. Iterate cases() to get matched histories."""

from random import Random

# Opening, first event (gain/loss), second event (gain/loss), final and opening questions.
_STORIES = (
    (
        "The ferry left the island with {} passengers.",
        ("At the pier {} boarded.", "At the pier {} got off."),
        ("Another {} came aboard at the fort.", "At the fort {} went ashore."),
        "How many passengers are aboard now?", "How many passengers left the island on the ferry?",
    ),
    (
        "A baker set out {} rolls in the window.",
        ("She put {} more beside them.", "She sold {} from the window."),
        ("Her son slipped {} onto the display.", "Her son took {} off the display for lunch."),
        "How many rolls are in the window now?", "How many rolls did the baker set out at first?",
    ),
    (
        "When the music began, {} couples were dancing.",
        ("During the verse {} more joined in.", "During the verse {} stopped dancing."),
        ("The chorus drew {} more couples onto the dance floor.", "At the chorus {} couples sat down."),
        "How many couples are dancing now?", "How many couples were dancing when the music began?",
    ),
    (
        "The editor opened a draft with {} photos.",
        ("He inserted {} from the archive.", "He cut {} that were out of focus."),
        ("In the last pass he included {} more.", "In the last pass he deleted {}."),
        "How many photos does the draft contain now?", "How many photos did the draft have when he opened it?",
    ),
    (
        "At sunrise {} seals lay on the sandbar.",
        ("Soon {} more hauled themselves up onto the sand.", "Soon {} slid into the water."),
        ("By the next count another {} had climbed ashore there.", "By the next count {} had swum away."),
        "How many seals are on the sandbar now?", "What was the seal count on the sandbar at sunrise?",
    ),
    (
        "The repair shop had {} bikes awaiting service at opening time.",
        ("Customers dropped off {} for repairs.", "The mechanics finished work on {}."),
        ("A courier brought in {} more for service.", "The afternoon crew fixed {} from the queue."),
        "How many bikes still need service?", "How many bikes were waiting for service at opening time?",
    ),
    (
        "The potter counted {} mugs on the drying rack.",
        ("She set {} fresh ones on the rack.", "She carried {} from the rack to the kiln."),
        ("An apprentice placed {} more there.", "An apprentice lifted {} off the rack."),
        "What's the mug count on the rack now?", "How many mugs did the potter count before moving any?",
    ),
    (
        "The band had {} songs on its set list before rehearsal.",
        ("The singer penciled in {} more.", "The singer crossed out {}."),
        ("After rehearsal the band put {} new songs on the list.", "After rehearsal the band dropped {} from the list."),
        "How many songs are on the set list now?", "How long was the original set list in songs?",
    ),

    (
        "At dawn the west pasture held {} sheep.",
        ("A shepherd drove {} in through the gate.", "A shepherd led {} out through the gate."),
        ("Later {} wandered in from the hills.", "Later {} strayed into the next field."),
        "How many sheep are in the west pasture now?", "How many sheep were in the west pasture at dawn?",
    ),
    (
        "The club began the season with {} members.",
        ("In May {} signed up.", "In May {} resigned."),
        ("In June the club welcomed {} new members.", "In June {} left the club."),
        "What's the club's membership now?", "What was the club's membership at the start of the season?",
    ),
    (
        "A stack on the desk held {} letters.",
        ("The clerk laid {} more on top.", "The clerk pulled {} out to answer."),
        ("The next delivery brought {} more to the stack.", "An assistant took {} from the stack to file."),
        "How many letters are in the stack now?", "How many letters were in the stack before the clerk touched it?",
    ),
    (
        "The climbing wall had {} routes open on Monday.",
        ("On Tuesday the crew opened {} new ones.", "On Tuesday the crew closed {} for repairs."),
        ("On Wednesday {} more opened to climbers.", "On Wednesday staff roped off {} open routes."),
        "How many routes are open now?", "How many routes could people climb on Monday?",
    ),
    (
        "A gardener found {} weeds in the herb bed on Friday.",
        ("Over the weekend {} more sprouted.", "Over the weekend she pulled {} out."),
        ("On Monday {} new ones came up.", "On Monday her helper dug up {} weeds."),
        "How many weeds are growing in the herb bed now?", "How many weeds did the gardener find on Friday?",
    ),
    (
        "The hotel had {} vacant rooms at noon.",
        ("Guests checked out of {} rooms.", "New guests took {} rooms."),
        ("Later {} occupied rooms emptied out.", "Later the night clerk filled {} vacancies."),
        "How many rooms are vacant now?", "How many rooms were vacant at noon?",
    ),
    (
        "A child had {} marbles in a pouch before the game.",
        ("She won {} and tucked them inside.", "She lost {} from the pouch to a friend."),
        ("On the way home she put {} found marbles in the pouch.", "On the way home {} fell through a hole in the pouch."),
        "How many marbles does the pouch hold now?", "How many marbles were in the pouch before the game?",
    ),
    (
        "There were {} boats tied to the dock when the fog lifted.",
        ("Before lunch {} more tied up there.", "Before lunch {} cast off."),
        ("That afternoon the crew moored {} more at the dock.", "That afternoon {} left the dock for open water."),
        "How many boats are tied to the dock now?", "How many boats were tied up there when the fog lifted?",
    ),

    (
        "A tailor started the coat with {} buttons sewn on.",
        ("He stitched on {} more.", "He snipped off {}."),
        ("At the fitting he attached {} extra buttons.", "At the fitting {} came loose and fell off."),
        "How many buttons are attached to the coat now?", "How many buttons were on the coat to begin with?",
    ),
    (
        "At the first bell {} students were in the lab.",
        ("Just then {} came in from the hall.", "Just then {} stepped into the hall."),
        ("A minute later {} more entered the lab.", "A minute later {} left for the library."),
        "How many students are in the lab now?", "How many students were in the lab at the first bell?",
    ),
    (
        "The film festival had {} entries before the weekend.",
        ("On Saturday {} new entries came in.", "On Saturday the judges disqualified {} entries."),
        ("On Sunday the festival accepted {} late entries.", "On Sunday filmmakers withdrew {} entries."),
        "How many entries are in the festival now?", "How many entries did the festival have before the weekend?",
    ),
    (
        "There were {} candles burning in the chapel at dusk.",
        ("A visitor lit {} more.", "A draft blew out {}."),
        ("Later the caretaker lit {} fresh ones.", "Later the caretaker put out {}."),
        "How many candles are burning now?", "How many candles were burning at dusk?",
    ),
    (
        "The morning shift began with {} orders waiting to ship.",
        ("The sales desk sent over {} new orders.", "The crew shipped {} orders."),
        ("After lunch {} new orders joined the queue.", "After lunch customers canceled {} waiting orders."),
        "How many orders are waiting to ship now?", "How many orders were waiting when the morning shift began?",
    ),
    (
        "An artist had {} sketches pinned to a board before class.",
        ("During class she pinned up {} more.", "During class she unpinned {}."),
        ("After class she hung {} new sketches on the board.", "After class she took {} down to frame."),
        "How many sketches are on the board now?", "How many sketches were on the board before class?",
    ),
    (
        "The library van set off with {} books on board.",
        ("At the school it collected {} books.", "At the school it delivered {} books."),
        ("At the park readers returned {} books to the van.", "At the park readers borrowed {} books from the van."),
        "How many books are in the van now?", "How many books did the van set off with?",
    ),
    (
        "The puzzle had {} empty spaces when Ben took over.",
        ("He pulled out {} misplaced pieces.", "He filled {} spaces."),
        ("Then he lifted {} pieces out of the puzzle.", "Then he fitted {} pieces into empty spots."),
        "How many spaces are empty now?", "How many spaces were empty when Ben took over?",
    ),

    (
        "The shelter was caring for {} cats at the start of the week.",
        ("It took in {} strays.", "Families adopted {} of the cats."),
        ("Later a rescue group brought {} more cats to the shelter.", "Later {} went home with their owners."),
        "How many cats are in the shelter's care now?", "How many cats were in its care at the start of the week?",
    ),
    (
        "The choir had {} singers on stage as the curtain rose.",
        ("From the wings {} more came on stage.", "During the introduction {} went backstage."),
        ("For the next song {} more joined them on stage.", "For the next song {} stepped off stage."),
        "How many singers are on stage now?", "How many singers were on stage as the curtain rose?",
    ),
    (
        "The parking lot held {} cars at daybreak.",
        ("Before breakfast {} more pulled in.", "Before breakfast {} drove out."),
        ("During breakfast {} more parked there.", "During breakfast {} left the lot."),
        "How many cars are in the lot now?", "How many cars were in the lot at daybreak?",
    ),
    (
        "The first version of the map showed {} footpaths.",
        ("A surveyor drew in {} new ones.", "A surveyor erased {}."),
        ("The editor marked {} more paths on the map.", "The editor removed {} paths from the map."),
        "How many footpaths does the map show now?", "How many footpaths did the first version show?",
    ),
    (
        "A picnic basket contained {} apples before the walk.",
        ("At the orchard we put {} more in.", "At the orchard we ate {} from the basket."),
        ("At the farm a friend slipped {} more into the basket.", "At the farm we gave away {} from the basket."),
        "How many apples are in the basket now?", "How many apples were packed before the walk?",
    ),
    (
        "The printer had {} jobs in its queue at nine.",
        ("The office sent {} new jobs to the printer.", "The printer finished {} jobs."),
        ("A little later {} more jobs arrived.", "A little later the operator canceled {} queued jobs."),
        "What's the length of the print queue now?", "How many jobs were queued at nine?",
    ),
    (
        "A bracelet had {} beads on its cord before the lesson.",
        ("The teacher threaded {} more onto it.", "The teacher slid {} off the cord."),
        ("Her pupil strung {} more on the same cord.", "Her pupil took {} off to change the pattern."),
        "How many beads are on the cord now?", "How many beads were on the bracelet before the lesson?",
    ),
    (
        "The campsite had {} tents standing at sunrise.",
        ("By breakfast campers had pitched {} more.", "By breakfast campers had packed up {}."),
        ("At midday a group put up {} new tents.", "At midday a group took down {} tents."),
        "How many tents are standing now?", "What was the count of standing tents at sunrise?",
    ),

    (
        "On the first day the gallery had {} paintings on display.",
        ("The curator hung {} more the next morning.", "The curator took {} down the next morning."),
        ("That evening {} more went on display.", "That evening {} went back into storage from the display."),
        "How many paintings are on display now?", "How many paintings were on display on the first day?",
    ),
    (
        "The pond held {} ducks just before the rain.",
        ("As the rain began {} more landed on the pond.", "As the rain began {} flew away."),
        ("Once it cleared {} more waddled into the pond.", "Once it cleared {} climbed out onto the bank."),
        "How many ducks are in the pond now?", "How many ducks were in the pond just before the rain?",
    ),
    (
        "The lunch line had {} people in it when the doors opened.",
        ("Just then {} joined the line.", "Just then {} gave up and left the line."),
        ("A moment later {} more got in line.", "A moment later {} were served and left the line."),
        "How many people are in line now?", "How many people were in line when the doors opened?",
    ),
    (
        "Mia had {} unread messages when she woke up.",
        ("Before breakfast {} new messages arrived unread.", "Before breakfast she read {} of them."),
        ("On the bus she received {} more without opening them.", "On the bus she read {} unread messages."),
        "How many unread messages does Mia have now?", "How many unread messages did Mia wake up to?",
    ),
    (
        "A farmer counted {} eggs in a crate before breakfast.",
        ("He put {} more in from the coop.", "He used {} from the crate for breakfast."),
        ("A neighbor then tucked {} more into the crate.", "A neighbor then borrowed {} from the crate."),
        "How many eggs are in the crate now?", "How many eggs did the farmer count before breakfast?",
    ),
    (
        "The train started its run with {} freight cars.",
        ("At the mill workers coupled on {} more.", "At the mill workers uncoupled {}."),
        ("At the yard the crew attached {} extra cars.", "At the yard the crew detached {} cars."),
        "How many freight cars does the train have now?", "How many freight cars did the train start with?",
    ),
    (
        "A bowl held {} raffle tickets when the fair opened.",
        ("The host dropped {} more into it.", "The host drew {} and set them aside."),
        ("Later a volunteer slipped {} new tickets into the bowl.", "Later a volunteer threw out {} torn tickets from the bowl."),
        "How many tickets are in the bowl now?", "How many tickets were in the bowl when the fair opened?",
    ),
    (
        "The trail crew found {} fallen trees blocking the path on Monday.",
        ("Overnight {} more fell across it.", "Overnight the crew cleared {}."),
        ("On Tuesday the wind knocked {} more trees across the path.", "On Tuesday workers hauled {} blocking trees away."),
        "How many trees are blocking the path now?", "How many fallen trees did the crew find on Monday?",
    ),

    (
        "The pool had {} swimmers in the water at the whistle.",
        ("Right away {} more jumped in.", "Right away {} climbed out."),
        ("Soon {} more dived in.", "Soon {} got out to dry off."),
        "How many swimmers are in the water now?", "How many swimmers were in the water at the whistle?",
    ),
    (
        "Nora had {} stamps in her album before the swap.",
        ("At the swap she pasted in {} new stamps.", "At the swap she traded away {} from the album."),
        ("Back home she mounted {} more in the album.", "Back home she moved {} to a separate album."),
        "How many stamps are in Nora's original album now?", "How many stamps were in Nora's album before the swap?",
    ),
    (
        "The inn had {} guests booked for dinner as of noon.",
        ("In the afternoon {} more booked dinner.", "In the afternoon {} canceled their dinner plans."),
        ("Just before dinner the host booked {} extra guests.", "Just before dinner {} called to cancel."),
        "How many guests are booked for dinner now?", "How many dinner guests were booked as of noon?",
    ),
    (
        "There were {} full bottles on the milk truck at the depot.",
        ("At the dairy the driver loaded {} more full bottles.", "At the dairy the driver unloaded {} full bottles."),
        ("At the market she picked up {} more full bottles.", "At the market she delivered {} full bottles."),
        "How many full bottles are on the truck now?", "How many full bottles were on the truck at the depot?",
    ),
    (
        "The orchestra had {} chairs set out before practice.",
        ("The conductor brought out {} more.", "The conductor folded up {} and put them away."),
        ("Later the crew set out {} extra chairs.", "Later the crew carried {} of the chairs away."),
        "How many chairs are set out now?", "How many chairs were set out before practice?",
    ),
    (
        "There were {} kites in the air when the contest began.",
        ("In the first round {} more took flight.", "In the first round {} crashed to the ground."),
        ("In the next round the teams launched {} more.", "In the next round the teams reeled {} back to the ground."),
        "How many kites are flying now?", "How many kites were flying when the contest began?",
    ),
    (
        "At the start of the shift {} taxis were available for hire.",
        ("After the rush {} busy taxis became available.", "During the rush {} available taxis took fares."),
        ("Later {} more taxis came on duty ready for hire.", "Later {} idle taxis went off duty."),
        "How many taxis are available for hire now?", "How many taxis were available at the start of the shift?",
    ),
    (
        "A tree had {} ripe pears on it at the first count.",
        ("Overnight {} more ripened.", "Overnight {} ripe ones fell off."),
        ("During the day {} more turned ripe.", "During the day a grower picked {} ripe ones."),
        "How many ripe pears are on the tree now?", "How many ripe pears were on the tree at the first count?",
    ),
)


def cases():
    """Yield the same six contrasts per story in user and offline tool histories."""
    eligible = [
        (start, a, b)
        for start in range(11, 33)
        # Use plural counts throughout so both directions fit the same prose.
        for a in range(2, 10)
        for b in range(2, 10)
        if a != b and a + b < start
        and (17 * start + 11 * a + 7 * b) % 5 == 4
        and (start + a + b) % 2 == 1
    ]
    amounts = Random(68231).sample(eligible, len(_STORIES))
    signs = ((1, 1), (1, -1), (-1, 1), (-1, -1))
    for i, (opening, first, second, final, initial) in enumerate(_STORIES):
        start, a, b = amounts[i]
        # Balance which two-event record shares its prefix and its text with controls.
        x, y = signs[i % len(signs)]
        variants = [
            ("two", p, q, final, start + p * a + q * b) for p, q in signs
        ]
        variants.extend([("one", x, 0, final, start + x * a), ("read", x, y, initial, start)])
        for role in ("user", "tool"):
            for task, p, q, question, answer in variants:
                record = opening.format(start) + " " + first[p < 0].format(a)
                if q:
                    record += " " + second[q < 0].format(b)
                if role == "user":
                    messages = [{"role": "user", "content": f"{record} {question}"}]
                else:
                    messages = [
                        {"role": "user", "content": question},
                        {"role": "assistant", "tool_call": {"name": "get_record", "arguments": []}},
                        {"role": "tool", "content": record},
                    ]
                yield {
                    "task": task,
                    "pair": f"word-{role}-{i}",
                    "tools": [{"name": "get_record", "description": "Read the current record.", "parameters": []}],
                    "messages": messages,
                    "target": {"role": "assistant", "content": str(answer)},
                }
