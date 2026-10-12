"""Twelve Angry Men as a causal graph.

Run this file to regenerate `twelve-angry-men.json` beside it. The emitted form
is the fixed point of a round trip, so reading the shipped file and writing it
back is a textual no-op, which is the same convention `speeding_camera.py` uses.

Built against the 1957 Reginald Rose teleplay, with the quoted arguments in
`12AM_ARGUMENT_EXTRACTION.md` at the project root. Where a comment gives a
number or a phrase in quotes, it is the play's.

A boy is on trial for stabbing his father. The jury votes 11-1 guilty and then
spends ninety minutes taking the case apart. Almost nothing new is learned: no
witness is recalled, no evidence re-tested. What changes is which
already-available facts the jury conditions on, and which structural links it
notices. That is the shape of a reveal game over a fixed graph.

THE DISCIPLINE. An arrow goes in only where something literally produces
something else. Facts that merely travel together get a LATENT COMMON CAUSE and
no arrow between them; what the jury sees is an EFFECT of the latent, not the
latent. Where a juror had to READ SOMETHING OFF A PERSON, the observation is
VIRTUAL EVIDENCE with a stated likelihood ratio -- a clamp there is
indistinguishable from rewriting the node's prior, and would assert as certain
the claims that are pure interpretation. Documents and physical objects are
clamped: the police record, the transcript, the apartment diagram, the
coroner's exhibits, the knife on the table.

FOUR THINGS THE PLAY GETS RIGHT THAT A PARAPHRASE LOSES.

1. EXACTLY ONE PERSON STABBED HIM. The father is dead, so "the boy did it" and
   "somebody else did it" are mutually exclusive and jointly exhaustive. That is
   `logical.Exactly(1)` over the two, OBSERVED TRUE -- and it is what makes the
   8th Juror's list of the father's enemies ("he could have been murdered by one
   of many men he served time with in prison. By a bookmaker. By a man he'd
   beaten up") bear on the verdict at all. Without the constraint the two nodes
   are independent and the whole list is inert: raising the chance somebody else
   did it would not lower the chance the boy did.

2. THE EL ARGUMENT IS A DEFINITION, NOT A CAUSAL CHAIN. The 8th Juror does not
   argue that trains are loud and the old man may therefore have misheard. He
   assembles three facts already in evidence: she saw it through the LAST TWO
   CARS; an el takes TEN SECONDS to pass a point; the old man heard the shout a
   SPLIT SECOND before the body fell. Those three together ARE the claim that
   the el had been roaring past his window when the shout was made. A
   three-constituent `logical.And`, rows exactly 0 and 1.

3. THE OLD MAN IS MISTAKEN, NOT LYING. My earlier version gave him a motive to
   lie. The play does not. The 8th Juror's reconstruction is explicit: "He got
   up, tried to get to the door, heard someone racing down the stairs, and
   ASSUMED it was the boy." So the defeater is a rival explanation that is
   itself a real event. `somebody was on the stairs` is an `Or` over the boy
   fleeing and the real killer fleeing, and when the timing gate closes it
   explains his testimony equally well either way -- the likelihood ratio goes
   to exactly 1.00. Not discredited: silent. That is a better epistemic object
   than an impeached witness, and it was the play's all along.

4. THE PROSECUTION'S OWN EXHIBITS ARGUE FOR ACQUITTAL, in three places: the
   downward wound into a man five inches taller, the boy coming home at three in
   the morning, and the knife wiped clean of fingerprints. All three enter as
   NEGATIVE weights. The 11th Juror's "where did his panic start and where did
   it end?" is what the third one is.

AND THE CONJUNCTIONS COST SOMETHING. A definition over binary nodes is only
exact if the constituents were THRESHOLDED to make it so -- "he cannot cross a
room much faster than a foot a second" AND "it is fifty-five feet from his bed
to the front door" IS "it took him more than fifteen seconds", but only because
both were cut to that purpose. That discretization is a modelling choice
somebody can contest, and it is the real work in turning a quantitative argument
into nodes.

ONE BEAT WILL NOT FIT, which is the most useful thing here. The 5th Juror's
"nobody who ever used a switch knife stabs overhand" reveals no fact: the
upbringing is agreed on page one and the wound was in evidence from the first
minute. What he supplies is the LINK between them, which in this formalism is a
claim about a CPD rather than about a node, so a reveal game over a fixed graph
cannot carry it. The el argument is only barely expressible for the same reason:
it is modelled here as a definitional node that must be PRESENT BEFORE HE
SPEAKS, so what he "reveals" is only the one constituent the room lacked.

Deliberately left out, all defensible, all costing nodes: the voice
identification out of five voices blindfolded; the knife shown to three friends
two hours before; the friend who testified the boy had broken his own knife; the
court-appointed lawyer; and `stress` taking the hypothesis as a parent with the
opposite sign (an innocent boy who walked in on the body is in a worse state
than a guilty one who knew).

The verdict is not a node. "Guilty beyond a reasonable doubt" is a threshold on
a posterior -- a question somebody asks of this document. The judge's charge
notes the death sentence is mandatory here, which is an argument for setting
that threshold high and still not a fact about the structure.
"""

import math

import probability_flow
from probability_flow import CPT, CausalGraph, Gate, IndependentEvidence, logical

#: The reasonable-doubt line. Not in the graph; this is the reader's threshold.
DOUBT = 0.90


def _odds(p):
    return p / (1.0 - p)


def _bits(frm, to):
    """The weight, in bits, that moves a node's probability from `frm` to `to`.

    Authored this way on purpose: every number below is then a CONDITIONAL
    somebody can argue with, and the bit value is derived. Bit literals would
    make the document a function of arithmetic done by hand rather than of the
    claims.
    """
    return math.log2(_odds(to) / _odds(frm))


def build() -> CausalGraph:
    g = CausalGraph("Did the boy stab his father?")
    g.produced_by = {
        "library": f"probability-flow {probability_flow.__version__}",
        "generator": "examples/twelve_angry_men.py",
        "source": "Reginald Rose, Twelve Angry Men (1957); quotations per "
                  "12AM_ARGUMENT_EXTRACTION.md",
    }

    def var(name, desc, prior=None):
        v = g.add_variable(name)
        v.description = desc
        if prior is not None:
            v.set_prior(prior)
        return v

    #: who stabbed him ------------------------------------------------------
    beating = var("The father hit the boy twice at eight o'clock that evening",
                  "Heard by the neighbours across the hall, who also saw the "
                  "boy walk angrily out of the house. A parent of the motive "
                  "AND of the state that destroys the alibi: one agreed fact "
                  "cutting both ways.", prior=0.10)
    upbringing = var("The boy grew up in the slums, among people who settle "
                     "things with knives",
                     "Agreed by everyone, and read in opposite directions by "
                     "the 10th Juror and the 5th. Parent of two different "
                     "latents, which is why it moves the verdict two ways at "
                     "once.", prior=0.50)

    streak = var("The boy is the kind of person who settles things with a knife",
                 "LATENT, never observed. The record is its effect and the "
                 "stabbing would be its other effect. What a propensity "
                 "argument is actually about.")
    upbringing.causes(streak, p_if=0.22, p_if_not=0.03)

    record = var("The boy has a record of violence",
                 "Children's Court at ten, reform school at fifteen, mugging, "
                 "twice picked up for knife fighting. An EFFECT of the "
                 "disposition, and partly of the neighbourhood by itself -- "
                 "which is what lets the upbringing explain some of it away.")
    streak.causes(record)
    upbringing.causes(record)
    record.set_cpd(IndependentEvidence(
        baseline=0.03,
        weights={streak: _bits(0.03, 0.45), upbringing: _bits(0.03, 0.12)},
    ))

    knife_hand = var("The boy had used a switchblade often enough to know how "
                     "it is held",
                     "LATENT. The 5th Juror does not testify about the boy; he "
                     "testifies about what growing up there teaches you, so "
                     "this is inferred from the upbringing rather than seen.")
    upbringing.causes(knife_hand, p_if=0.55, p_if_not=0.08)

    furious = var("The boy was in a fury at his father",
                  "His state of mind that evening, and the cause the shout and "
                  "the killing have in common -- which is why the shout is "
                  "evidence about the killing only through here. 'I can't see "
                  "two slaps in the face provoking him into committing "
                  "murder.'")
    beating.causes(furious, p_if=0.70, p_if_not=0.02)

    did_it = var("The boy stabbed his father", "The claim under debate.")
    furious.causes(did_it)
    streak.causes(did_it)
    did_it.set_cpd(IndependentEvidence(
        baseline=0.001,                        # neither fury nor disposition
        weights={furious: _bits(0.001, 0.018), streak: _bits(0.001, 0.004)},
    ))

    enemies = var("The father was an ex-convict, a losing gambler and a bar "
                  "fighter",
                  "'A tough, cruel, primitive kind of man who never held a job "
                  "for more than six months in his life.' Undisputed "
                  "background, and the 8th Juror's reason for thinking there "
                  "were other candidates.", prior=0.35)
    other = var("Somebody other than the boy stabbed him",
                "LATENT, with everyone who is not the boy folded into one "
                "node -- the modelling choice to argue with here.")
    enemies.causes(other, p_if=0.25, p_if_not=0.04)

    # THE CONSTRAINT THAT MAKES ALTERNATIVE SUSPECTS MATTER. The father is dead
    # with a knife in his chest, so exactly one of these is true. Observed, and
    # conditioning on it is what turns "somebody else might have" into "so the
    # boy probably did not".
    stabbed = g.add_definition("Exactly one of them stabbed him")
    stabbed.description = (
        "Constituted by the two suspects, not caused by them. Observed true: "
        "the police found the father with a knife in his chest.")
    did_it.constitutes(stabbed)
    other.constitutes(stabbed)
    stabbed.set_cpd(logical.Exactly(1, over=[did_it, other]))

    #: the el, and the shout ------------------------------------------------
    train = var("An elevated train was passing the window at that moment",
                "LATENT. The hinge of the play: what the woman claims to have "
                "seen through, and what the old man could not have heard "
                "over.", prior=0.20)

    last_two_cars = var("She placed the stabbing in the windows of the last "
                        "two cars",
                        "Her own testimony, and the 8th Juror's lever. An "
                        "effect of there being a train at all.")
    train.causes(last_two_cars, p_if=0.55, p_if_not=0.01)

    ten_seconds = var("An el train at medium speed takes ten seconds to pass a "
                      "given point",
                      "The one thing the 8th Juror actually establishes in the "
                      "room. The 6th Juror, who has just spent three days "
                      "painting an apartment over an el line, supplies the "
                      "rest.", prior=0.60)

    split_second = var("He heard the shout and the body fall a split second "
                       "apart",
                       "The old man's own testimony, recited by the 3rd Juror "
                       "on the first ballot as part of the case FOR guilt.",
                       prior=0.50)

    # THE 8th JUROR'S ARGUMENT, AS A DEFINITION. "Since the woman saw the
    # stabbing through the last two cars we can assume that the boy fell to the
    # floor just as the train passed by. Therefore, the el train had been
    # roaring by the old man's window for a full ten seconds before the body
    # fell." The three facts together ARE the conclusion; nothing causes it.
    el_at_shout = g.add_definition("The el was roaring past his window when "
                                   "the shout was made")
    el_at_shout.description = (
        "Constituted by three facts already in evidence. The argument is an "
        "arithmetic one and its rows are exactly 0 and 1 -- which is also why "
        "the node must exist in the graph before anybody speaks, since what "
        "the 8th Juror reveals is only the ten seconds.")
    for part in (last_two_cars, ten_seconds, split_second):
        part.constitutes(el_at_shout)
    el_at_shout.set_cpd(logical.And(over=[last_two_cars, ten_seconds,
                                          split_second]))

    shout = var("The boy shouted 'I'm going to kill you'",
                "Caused by the fury, not by the killing. 'How many times has "
                "each of us used it? Probably hundreds.' The 3rd Juror shouts "
                "it at the 8th before the play is over.")
    furious.causes(shout, p_if=0.50, p_if_not=0.01)

    #: the old man ----------------------------------------------------------
    diminished = var("The old man has been defeated by life and goes unheard",
                     "LATENT. 'A mild, gentle old man, long since defeated by "
                     "life.' Demoted from my earlier version: the play's own "
                     "defeater for his testimony is honest error, not vanity, "
                     "so this carries a small term and not the argument.",
                     prior=0.35)
    diminished.add_evidence("the 9th Juror reads the man",
                            p_if=0.65, p_if_not=0.20).description = (
        "His clothes, his walk, the way he had to be helped into the chair. "
        "One juror in twelve drew the inference, which is about the strength "
        "the channel should carry.")

    flat = var("The old man lives in the second-floor flat directly beneath",
               "On the record from the first morning: it is how he is a "
               "witness at all, and an effect of the circumstance.")
    diminished.causes(flat, p_if=0.85, p_if_not=0.35)

    frail = var("A stroke last year left the old man dragging one leg",
                "LATENT: the condition, as against the walk the jury watched. "
                "He is seventy, takes pills when excited, and had to be helped "
                "into the witness chair.")
    diminished.causes(frail, p_if=0.55, p_if_not=0.20)
    frail.add_evidence("the walk to the witness chair",
                       p_if=0.80, p_if_not=0.08).description = (
        "Watched by twelve men for three days, and still a sign rather than a "
        "diagnosis.")

    gait = var("He cannot cross a room much faster than a foot a second",
               "LATENT, and thresholded on purpose: paired with the distance "
               "below, the conjunction is exactly the fifteen-second claim.")
    frail.causes(gait, p_if=0.85, p_if_not=0.10)
    gait.add_evidence("the 8th Juror paces it out in forty-two seconds",
                      p_if=0.80, p_if_not=0.25).description = (
        "Shuffling, dragging one leg, on a jury-room floor, at a speed he is "
        "guessing at -- and the 11th Juror says it was still quicker than the "
        "old man managed in court. A fallible instrument, not a measurement.")

    distance = var("It is fifty-five feet from his bed to the front door",
                   "Twelve feet to the bedroom door and forty-three feet six "
                   "down the hall, off the apartment diagram the 8th Juror "
                   "asks for. A court exhibit, so it is clamped.", prior=0.50)

    # DEFINITIONAL. The time it took is not caused by his speed and the
    # distance -- it IS his speed over that distance.
    too_slow = g.add_definition("He could not have reached the front door in "
                                "fifteen seconds")
    too_slow.description = (
        "'He had to get up out of bed, walk twelve feet, open the bedroom "
        "door, walk forty-three feet and open the front door -- all in fifteen "
        "seconds.' Constituted by a speed and a distance.")
    gait.constitutes(too_slow)
    distance.constitutes(too_slow)
    too_slow.set_cpd(logical.And(over=[gait, distance]))

    wants_to_matter = var("The old man wanted, for once, to be certain about "
                          "something",
                          "LATENT, and now a minor term: it sharpens a "
                          "tentative identification into a positive one, which "
                          "is all the play asks of it.")
    diminished.causes(wants_to_matter, p_if=0.55, p_if_not=0.08)

    heard = var("The old man testified he heard the shout and the body fall",
                "Evidence about the shout only to the extent he could hear "
                "anything at all.")
    shout.causes(heard)
    wants_to_matter.causes(heard)
    el_at_shout.causes(heard)                  # gate source
    heard.set_cpd(IndependentEvidence(
        baseline=0.02,
        weights={shout: _bits(0.02, 0.90), wants_to_matter: _bits(0.02, 0.25)},
        # 'It's not possible that he could have heard it.' Hard gating is 0.0.
        gates=[Gate(el_at_shout, modulates=shout, weight_when_gated=0.0)],
    ))

    #: who was on the stairs -------------------------------------------------
    fled = var("The boy ran from the apartment seconds after the death",
               "An effect of the killing, not the same proposition as it.")
    did_it.causes(fled, p_if=0.80, p_if_not=0.05)

    other_fled = var("Whoever else stabbed him went down those stairs",
                     "The other half of the rival explanation, and the reason "
                     "it is not special pleading: somebody left that "
                     "apartment, because somebody was in it.")
    other.causes(other_fled, p_if=0.85, p_if_not=0.02)

    # 'He got up, tried to get to the door, heard someone racing down the
    # stairs, and assumed it was the boy.' Somebody was on those stairs either
    # way -- which is exactly why, once the gate closes, the testimony stops
    # discriminating. A DEFINITION: "somebody ran" IS "the boy ran or the other
    # one ran".
    on_the_stairs = g.add_definition("Somebody was racing down the stairs")
    on_the_stairs.description = (
        "Constituted by the two people who could have been running. Never "
        "observed, and never in doubt.")
    fled.constitutes(on_the_stairs)
    other_fled.constitutes(on_the_stairs)
    on_the_stairs.set_cpd(logical.Or(over=[fled, other_fled]))

    saw_run = var("The old man testified he saw the boy run down the stairs",
                  "Two things must hold for this to be evidence: somebody was "
                  "on the stairs, and he reached his door in time to see WHO. "
                  "Close the second and only the first is left.")
    on_the_stairs.causes(saw_run)
    fled.causes(saw_run)
    wants_to_matter.causes(saw_run)
    too_slow.causes(saw_run)                   # gate source
    saw_run.set_cpd(IndependentEvidence(
        baseline=0.01,
        weights={on_the_stairs: _bits(0.01, 0.30),
                 fled: _bits(0.30, 0.95),
                 wants_to_matter: _bits(0.01, 0.03)},
        gates=[Gate(too_slow, modulates=fled, weight_when_gated=0.0)],
    ))

    #: the woman across the tracks ------------------------------------------
    in_bed = var("The woman had gone to bed and was tossing and turning",
                 "LATENT: what she said, not what anybody saw. 'She's dying "
                 "with the heat.' No reason to shade it, so the channel is "
                 "strong without being a clamp.", prior=0.50)
    in_bed.add_evidence("her own account of the night", p_if=0.92, p_if_not=0.20)

    needs_glasses = var("The woman needs glasses to see at a distance",
                        "LATENT: not an observable fact about a witness. What "
                        "is observable is on her nose, and one juror looked.",
                        prior=0.40)
    needs_glasses.add_evidence("the marks the 9th Juror saw on her nose",
                               p_if=0.60, p_if_not=0.10).description = (
        "Two deep marks on the sides of her nose, and she kept rubbing at "
        "them. Eleven men watched her for three days and did not see it, which "
        "is why this is a channel worth about six to one and not a certainty.")

    wearing_glasses = var("The woman had her glasses on when she looked",
                          "Never asked, and the case turns on it. Nobody wears "
                          "their glasses to bed.")
    in_bed.causes(wearing_glasses, p_if=0.05, p_if_not=0.70)

    unaided = g.add_definition("She was looking without her glasses")
    unaided.description = (
        "Constituted by its two parts. Note the negated constituent, which is "
        "what lets one mechanism cover 'and did not'.")
    needs_glasses.constitutes(unaided)
    wearing_glasses.constitutes(unaided)
    unaided.set_cpd(logical.And(over=[needs_glasses, (wearing_glasses, False)]))

    lights_out = var("The el was empty and running dark",
                     "The 10th Juror's rebuttal: 'this el train had no "
                     "passengers on it. The lights were out. And they proved "
                     "in court that at night you can look through the windows "
                     "of an el train when the lights are out.' A real answer, "
                     "and it enters as a gate on the obstruction.", prior=0.50)

    # Two obstructions that must COMPOUND -- no glasses and a train between her
    # and the window are worse together than either alone -- so the compound
    # goes through an upstream ADDITIVE node and the gate reads its outcome. An
    # upstream OR would give either one alone the full effect.
    blurred = var("She could not have made out who was holding the knife",
                  "Sixty feet, at night, across the tracks. Not whether "
                  "something happened -- whether she could tell WHO.")
    unaided.causes(blurred)
    train.causes(blurred)
    lights_out.causes(blurred)                 # gate source
    blurred.set_cpd(IndependentEvidence(
        baseline=0.05,                         # glasses on, clear line of sight
        weights={unaided: _bits(0.05, 0.85), train: _bits(0.05, 0.45)},
        gates=[Gate(lights_out, modulates=train,
                    weight_when_gated=_bits(0.05, 0.12))],
    ))

    she_saw = var("The woman testified she saw the boy stab his father",
                  "The identification itself, as against the report of a train "
                  "that came with it.")
    did_it.causes(she_saw)
    blurred.causes(she_saw)                    # gate source, and its own weight
    she_saw.set_cpd(IndependentEvidence(
        baseline=0.08,                         # clear view, and nothing happened
        weights={did_it: _bits(0.08, 0.93), blurred: _bits(0.08, 0.30)},
        gates=[Gate(blurred, modulates=did_it,
                    weight_when_gated=_bits(0.30, 0.40))],
    ))

    #: the knife -------------------------------------------------------------
    knife_common = var("Knives of that type are to be had in the neighbourhood",
                       "LATENT. The storekeeper 'said it was the only one of "
                       "its kind he had ever had in stock'.", prior=0.25)
    identical = var("An identical knife was bought at a pawnshop three blocks "
                    "from the boy's house",
                    "The 8th Juror puts it in the middle of the table. Six "
                    "dollars. An effect of the availability, not the "
                    "availability.")
    knife_common.causes(identical, p_if=0.80, p_if_not=0.02)

    weapon = var("The death weapon was the same unusual knife the boy had "
                 "bought",
                 "Identified in court by three friends who saw it that "
                 "evening. Worth 222 to 1 if the type is genuinely rare and 15 "
                 "to 1 if it is not. 'Aren't you asking us to accept a pretty "
                 "incredible coincidence?'")
    did_it.causes(weapon)
    knife_common.causes(weapon)
    weapon.set_cpd(IndependentEvidence(
        baseline=0.004,                        # not him, and the type is rare
        weights={did_it: _bits(0.004, 0.89),
                 knife_common: _bits(0.004, 0.06)},
        # He still used his own knife, so P(match | guilty) barely moves. What
        # moves is P(match | innocent): the gate restores the first while the
        # knife_common weight raises the second, and the RATIO collapses.
        gates=[Gate(knife_common, modulates=did_it,
                    weight_when_gated=_bits(0.06, 0.89))],
    ))

    #: the alibi -------------------------------------------------------------
    interrogation = var("He was questioned in the kitchen at three in the "
                        "morning with the body in the next room",
                        "The 4th Juror is asked what he saw at the pictures "
                        "last Monday and gets the second feature wrong, in a "
                        "warm room, with nobody accusing him of anything.",
                        prior=0.30)
    stress = var("The boy's recall was shot when he gave the alibi",
                 "LATENT, caused by two agreed facts rather than asserted as "
                 "one. The beating is a parent here as well as of the motive.")
    beating.causes(stress)
    interrogation.causes(stress)
    stress.set_cpd(IndependentEvidence(
        baseline=0.05,
        weights={interrogation: _bits(0.05, 0.60), beating: _bits(0.05, 0.25)},
    ))

    alibi = var("The boy could not name the films he said he had seen",
                "No gate here, and that is the point: a second strong cause of "
                "the same effect collapses a likelihood ratio without any "
                "undercutting at all.")
    did_it.causes(alibi)
    stress.causes(alibi)
    alibi.set_cpd(IndependentEvidence(
        baseline=0.03,
        weights={did_it: _bits(0.03, 0.80), stress: _bits(0.03, 0.50)},
    ))

    #: the prosecution's own exhibits, arguing the other way -----------------
    taller = var("The father was five inches taller than the boy",
                 "Six foot two against five foot seven, measured and in "
                 "evidence. Directly observable, so no latent behind it.",
                 prior=0.50)
    downward = var("The fatal wound was an overhand, downward thrust into the "
                   "chest",
                   "In evidence from the first minute of the trial. Entered by "
                   "the prosecution, and it argues for acquittal.")
    did_it.causes(downward)
    taller.causes(downward)
    knife_hand.causes(downward)
    # A TABLE, not an additive form: the height gap and the knife training mean
    # nothing unless the boy is the one holding the knife, so the parents are
    # asymmetric and no set of weights says this. An unknown assailant tells us
    # nothing about the angle, which is what the `otherwise` row is.
    downward.set_cpd(CPT()
        .when({did_it: True, taller: True,  knife_hand: True },  0.03)
        .when({did_it: True, taller: True,  knife_hand: False},  0.20)
        .when({did_it: True, taller: False, knife_hand: True },  0.15)
        .when({did_it: True, taller: False, knife_hand: False},  0.45)
        .otherwise(0.50))

    scream = var("The woman screamed, and then went to telephone the police",
                 "Her own testimony. The 11th Juror: 'the boy must certainly "
                 "have heard that scream and known that somebody saw "
                 "something.'", prior=0.50)
    returned = var("He came home at three in the morning and was taken in the "
                   "hallway",
                   "The 11th Juror: 'if he really had killed his father, why "
                   "would he come back three hours later?' The 3rd Juror's "
                   "answer -- he came back for the knife -- is what keeps this "
                   "from being decisive.")
    did_it.causes(returned)
    scream.causes(returned)                    # gate source
    returned.set_cpd(IndependentEvidence(
        # NEGATIVE: guilt argues against coming back. Deliberately modest,
        # because the prosecution's answer is live -- the 12th Juror: "I'll bet
        # he figured no one had seen him and that the body probably wasn't even
        # discovered yet." And the 4th Juror answers the scream too: "in his
        # state of panic he may not have heard it... he lived in a
        # neighbourhood where screams were fairly commonplace."
        baseline=0.80,                         # innocent, and no scream heard
        weights={did_it: _bits(0.80, 0.45)},
        gates=[Gate(scream, modulates=did_it,
                    weight_when_gated=_bits(0.80, 0.30))],
    ))

    wiped = var("The knife had been wiped clean of fingerprints",
                "The 4th Juror offers it as premeditation: 'he even remembered "
                "to wipe the knife clean.' The 11th Juror turns it over: 'he "
                "was calm enough to see to it that there were no fingerprints. "
                "Now where did his panic start and where did it end?' A boy "
                "who stabbed his father in a rage and ran does not stop to "
                "polish the handle.")
    # Also modest: the 4th Juror's reading of it as premeditation is a live
    # alternative, not a silly one. An LR of about 1 to 2 against.
    did_it.causes(wiped, p_if=0.30, p_if_not=0.60)

    g.hypothesis = did_it
    return g


#: What the jury has on the first ballot: documents, exhibits, and the fact
#: that three witnesses said what they said. Everything a juror had to read off
#: a person arrives below as a channel instead.
OPENING = {
    "Exactly one of them stabbed him": True,
    "The father hit the boy twice at eight o'clock that evening": True,
    "The boy grew up in the slums, among people who settle things with knives": True,
    "The boy has a record of violence": True,
    "The old man lives in the second-floor flat directly beneath": True,
    "He heard the shout and the body fall a split second apart": True,
    "She placed the stabbing in the windows of the last two cars": True,
    "The el was empty and running dark": True,
    "The woman screamed, and then went to telephone the police": True,
    "The old man testified he heard the shout and the body fall": True,
    "The old man testified he saw the boy run down the stairs": True,
    "The woman testified she saw the boy stab his father": True,
    "The death weapon was the same unusual knife the boy had bought": True,
    "The boy could not name the films he said he had seen": True,
}

#: One entry per beat, roughly in the order the play runs them.
BEATS = [
    ("The knife is not unique",
     {"An identical knife was bought at a pawnshop three blocks from the "
      "boy's house": True}),

    ("The father was not a model citizen",
     {"The father was an ex-convict, a losing gambler and a bar fighter": True}),

    ("Ten seconds for an el to pass a given point",
     {"An el train at medium speed takes ten seconds to pass a given point": True}),

    ("Fifty-five feet in fifteen seconds",
     {"A stroke last year left the old man dragging one leg:"
      "the walk to the witness chair": True,
      "He cannot cross a room much faster than a foot a second:"
      "the 8th Juror paces it out in forty-two seconds": True,
      "It is fifty-five feet from his bed to the front door": True}),

    ("A mild, gentle old man, long since defeated by life",
     {"The old man has been defeated by life and goes unheard:"
      "the 9th Juror reads the man": True}),

    ("You fumble your own movies under far less",
     {"He was questioned in the kitchen at three in the morning with the body "
      "in the next room": True}),

    ("Why would he come back three hours later?",
     {"He came home at three in the morning and was taken in the hallway": True,
      "The knife had been wiped clean of fingerprints": True}),

    # The 5th Juror's "nobody who ever used a switch knife stabs overhand" is
    # NOT a separate entry, and that is a finding rather than a tidying-up: he
    # reveals no fact, only the link between the upbringing (agreed on page
    # one) and the wound (in evidence from the first minute). A reveal game
    # over a fixed graph cannot carry a claim about a CPD.
    ("A downward thrust into a man five inches taller",
     {"The father was five inches taller than the boy": True,
      "The fatal wound was an overhand, downward thrust into the chest": True}),

    ("The marks on the sides of her nose",
     {"The woman had gone to bed and was tossing and turning:"
      "her own account of the night": True,
      "The woman needs glasses to see at a distance:"
      "the marks the 9th Juror saw on her nose": True}),
]

#: The two witnesses, for the leave-one-out question at the end.
WITNESSES = {
    "the old man downstairs": (
        "The old man testified he heard the shout and the body fall",
        "The old man testified he saw the boy run down the stairs"),
    "the woman across the tracks": (
        "The woman testified she saw the boy stab his father",
        "She placed the stabbing in the windows of the last two cars"),
}

#: Never observed. Every number these reach is inference, which is the property
#: that makes the virtual-evidence channels worth the trouble.
LATENTS = (
    "Somebody other than the boy stabbed him",
    "The boy is the kind of person who settles things with a knife",
    "The boy had used a switchblade often enough to know how it is held",
    "An elevated train was passing the window at that moment",
    "The el was roaring past his window when the shout was made",
    "The old man has been defeated by life and goes unheard",
    "A stroke last year left the old man dragging one leg",
    "He could not have reached the front door in fifteen seconds",
    "Somebody was racing down the stairs",
    "She was looking without her glasses",
    "She could not have made out who was holding the knife",
    "Knives of that type are to be had in the neighbourhood",
)


def _resolve(graph, mapping):
    return {graph.by_name(name): state for name, state in mapping.items()}


def cascade(graph=None):
    """P(guilty) after each stage, and the observation set it ends on."""
    graph = graph or build()
    guilt = graph.hypothesis
    observations = _resolve(graph, OPENING)

    rows = [("the first ballot", float(guilt.posterior(observations)))]
    for title, revealed in BEATS:
        observations.update(_resolve(graph, revealed))
        rows.append((title, float(guilt.posterior(observations))))
    return rows, observations


if __name__ == "__main__":
    import pathlib

    graph = build()
    graph.check()
    guilt = graph.hypothesis

    print(f"{len(graph)} variables, {len(graph.edges())} edges\n")

    rows, final = cascade(graph)
    width = max(len(t) for t, _ in rows)
    previous = None
    for title, p in rows:
        moved = "" if previous is None else f"{math.log2(_odds(p) / _odds(previous)):+6.2f}"
        verdict = "guilty" if p >= DOUBT else "      "
        print(f"{title:<{width}}  P(guilty) = {p:.4f}  {moved:>6}  {verdict}")
        previous = p

    print("\nthe latents, before the deliberation and after it:")
    for name in LATENTS:
        v = graph.by_name(name)
        print(f"  {float(v.posterior()):.4f} -> {float(v.posterior(final)):.4f}   {name}")

    # The old man's identification is not discredited. It goes SILENT: somebody
    # was on those stairs whoever did the stabbing, so once he cannot reach the
    # door in time his testimony stops telling the two apart.
    print("\nwhat the old man's identification is worth, priced without itself:")
    run = graph.by_name("The old man testified he saw the boy run down the stairs")
    slow = graph.by_name("He could not have reached the front door in fifteen seconds")
    opening = _resolve(graph, OPENING)
    for label, pin in (("he reached the door in time", False),
                       ("he did not", True)):
        ctx = {**opening, run: None, slow: pin}
        lr = math.log2(float(run.posterior({**ctx, guilt: True}))
                       / float(run.posterior({**ctx, guilt: False})))
        print(f"  {label:<30} {lr:+.2f} bits")

    print("\nleave one witness out of the finished case:")
    print(f"  {'the verdict as it stands':<36} {float(guilt.posterior(final)):.4f}")
    for label, names in WITNESSES.items():
        gone = {graph.by_name(n): None for n in names}
        print(f"  {'without ' + label:<36} "
              f"{float(guilt.posterior({**final, **gone})):.4f}")

    # Emit the CANONICAL form -- the fixed point of a round trip -- so reading
    # the shipped file and writing it back is a textual no-op.
    pathlib.Path(__file__).with_name("twelve-angry-men.json").write_text(
        CausalGraph.from_json(graph.to_json()).to_json()
    )
