"""probability-flow v1 — an exam.

Fill in each section and run it. Questions marked [CHECK] have an exact answer
you can verify with an assert. Questions marked [ARGUE] have no right answer yet
and are the ones worth arguing about.

Predict before you run, wherever a number is asked for.

    uv run python exam.py
"""

from probability_flow import (            # noqa: F401
    CPT, CausalGraph, Causal, Constitutive, Definitional, Edge, Table,
    Variable, marginals, posterior, render, to_text,
)

# =====================================================================
# A. Construction
# =====================================================================

# A1. Rain and Sprinkler both cause WetGrass. Rain 0.2, Sprinkler 0.4.
#     P(Wet | r, s): neither 0.05, rain only 0.80, sprinkler only 0.90,
#     both 0.99. Build it.
#
# A2. Try to build A1 using causes(wet, p_if=..., p_if_not=...) for BOTH
#     parents. What happens, and why is that the right behaviour?
#
# A3. [CHECK] P(WetGrass) with nothing observed. Predict, then assert.

g_A = CausalGraph('rain-sprinkler') # Note: is this field just the name of the graph? Is it ever used?

# define propositions
rain         = g_A.add_variable('rain')
sprinkler    = g_A.add_variable('sprinkler')
sidewalk_wet = g_A.add_variable('sidewalk_wet')

# set priors
rain.set_prior(0.2)
sprinkler.set_prior(0.4)

# 
rain.causes(sidewalk_wet)
sprinkler.causes(sidewalk_wet)

sidewalk_wet.set_cpd(CPT(causes=(rain, sprinkler), table=[
    [0.05, 0.90],
    [0.80, 0.99]
]))

# A2:

# g_A = CausalGraph('rain-sprinkler') # Note: is this field just the name of the graph? Is it ever used?
# rain         = g_A.add_variable('rain')
# sprinkler    = g_A.add_variable('sprinkler')
# sidewalk_wet = g_A.add_variable('sidewalk_wet')

# rain.causes(sidewalk_wet, p_if=0.8, p_if_not=0.05)
# sprinkler.causes(sidewalk_wet, p_if=0.9, p_if_not=0.05)

# Here I got: ValueError: cannot add the parent 'sprinkler' to 'sidewalk_wet': it already has a CPD, which was written for the parents (rain). Build the structure first, then set CPDs.
# This is reasonable because the causes shorthand can't work for multiple causal parents of the same node. Howver, does this work for "additive evidence?"

# A3
print(posterior(g_A, sidewalk_wet))

# A few observations here: it would be more natural to say graph.posterior(target) than posterior(graph, target) in my opinion
# Second, I would like to be able to directly use this float(posterior(g_A, sidewalk_wet)) should work and pick out the true probability (at least if it's a binary node.)


# =====================================================================
# B. The CPD forms
# =====================================================================

# B1. Express A1's WetGrass table all four ways: a positional dict, a CPT()
#     builder with .when()/.otherwise(), CPT(causes=..., table=...), and a
#     list of (conditions, value) pairs. [CHECK] all four give the same
#     posterior.

# I already did one, I guess the next one to check is 

sidewalk_wet.set_cpd(CPT()
                     .when({rain: True, sprinkler: True}, 0.99)
                     # Other cases...
                     .otherwise(0.01)) # This is extremely painful to actually write, we can't have this!
# I get that this one is kind of cool because it let's you skip all the boring ones

sidewalk_wet.set_cpd([
                ({rain: True , sprinkler: True }, 0.99),
                ({rain: True , sprinkler: False}, 0.80),
                ({rain: False, sprinkler: True }, 0.90),
                ({rain: False, sprinkler: False}, 0.01)])
# This one is also a bit painful to write but it's at least explict..

g_A.set_cpd(sidewalk_wet, 
            {(True,  True): 0.99, (True,  False): 0.8,
             (False, True): 0.90, (False, False): 0.01}) # It's a bit opaque which one I'm refering to on the off diag ones since it's not eplicit which one is indexed first. It's also a bit painful to write but not nearly as bad as the last one

# It seems like we have a real tradeoff here, we need to somehow have the condition be explicit without forcing the user to write out the conditions which are onerous.. so it's not really possible have both.
# Thinking about how these things might naturally be stored and generated it really seems like the Causes list + table is the way to go, but that one is also a bit of a brain teaser to figure out what condition goes in what place! But that's really more of a python indexing complexity, not one we are introducing...

#
# B2. In the CPT(causes=[...]) form, pass the causes in the OPPOSITE order to
#     the one you added the edges in, and transpose the table to match.
#     [CHECK] the answer is unchanged. Why is that true?

# Answer: Yes, I get it, this is clear to me, I skipped the exercise. The why is that it's the same graph just ordered the other way, the table would be transposed.

# B3. A node with THREE binary parents where only two rows are interesting and
#     the rest share a default. Write it with the fewest keystrokes you can.

# Okay this is getting tricky. I think that the fewest keystrokes would probably actually not be the one you are thinking... Let's see

g_A = CausalGraph('rain-sprinkler') # Note: is this field just the name of the graph? Is it ever used?

# define propositions
rain         = g_A.add_variable('rain')
sprinkler    = g_A.add_variable('sprinkler')
sidewalk_wet = g_A.add_variable('sidewalk_wet')

# set priors
rain.set_prior(0.2)
sprinkler.set_prior(0.4)

# 
rain.causes(sidewalk_wet)
sprinkler.causes(sidewalk_wet)


other = g_A.add_variable('other')
other.causes(sidewalk_wet)

sidewalk_wet.set_cpd(CPT()
                     .when({other:True, rain: True, sprinkler: True}, 0.99)
                     .when({other:True, rain: True, sprinkler: False}, 0.99)
                     .when({other:True, rain: False, sprinkler: True}, 0.99)
                     .otherwise(0.01)) # This is extremely painful to actually write, we can't have this!

sidewalk_wet.set_cpd(CPT(causes=[other, rain, sprinkler],
                     table=[
                         [[0.01, 0.01],
                          [0.01, 0.01]],
                          
                         [[0.01, 0.80],
                          [0.90, 0.99]],
                     ]))

# =====================================================================
# C. Observation and virtual evidence
# =====================================================================

# C1. [CHECK] A disease has prevalence 0.01. A test has sensitivity 0.90
#     (P(positive | disease)) and specificity 0.85 (P(negative | no disease)).
#     Predict P(disease | positive) BEFORE computing. Then build it two ways:
#       (a) the test as an ordinary child of the disease, observed directly
#       (b) the test as virtual evidence via add_evidence
#     Do they agree? Should they?
#
# C2. [CHECK] Declare the virtual evidence in C1 but do NOT observe it.
#     Assert that P(disease) is unchanged to 1e-12. Why is this guaranteed
#     rather than a coincidence?
#
# C3. Explain in one line the difference between these two, and give the two
#     numbers:
#         disease.observe(False)
#         disease.evidence.observe(False)
#
# C4. Observe the test positive, then "unobserve" it. [CHECK] you land back
#     exactly where you started.
#
# C5. A second, independent test with LR 3. [CHECK] observing both multiplies
#     the prior ODDS by exactly (LR1 * LR2). Note you can only have one
#     .evidence node per variable — how do you model the second test?


# =====================================================================
# D. More than two states
# =====================================================================

# D1. OceanTemp is cold/warm/hot with prior (0.5, 0.3, 0.2). It causes
#     Hurricane with P(H|cold)=0.10, P(H|warm)=0.25, P(H|hot)=0.35.
#     [CHECK] P(Hurricane), and P(OceanTemp | Hurricane).
#
# D2. Now make the EFFECT multi-state too: Hurricane becomes
#     Damage = none/moderate/severe, so you need a 3x3 matrix. Build it.
#
# D3. Try to give a variable a state called None. What happens, and why is
#     that the one reserved value?
#
# D4. A variable whose states are the numbers 10, 20, 30. Does index(10) mean
#     "state 10" or "position 10"? Check, and say why it resolves that way.


# =====================================================================
# E. Definitional nodes
# =====================================================================

# E1. Three suspects, A/B/C, priors 0.2/0.3/0.1. "SomeoneTookIt" is
#     definitional over them, and is true iff EXACTLY ONE of them did.
#     Build it. (Note this is not OR.)
#
# E2. [CHECK] With that graph, observe SomeoneTookIt true. What happens to
#     P(A)? Predict the direction first.
#
# E3. Try to give SomeoneTookIt an ordinary cause as well. What does the
#     library say, and restate the rule it is enforcing in your own words.
#
# E4. Try to give SomeoneTookIt a prior. Why is that refused?
#
# E5. [ARGUE] Burglary or Earthquake sets off an Alarm. Is the "or" here
#     definitional or causal? Defend your answer.


# =====================================================================
# F. Predict the number
# =====================================================================
# Write your prediction as a comment FIRST, then assert it.

# F1. [CHECK] Explaining away. Burglary 0.001, Earthquake 0.002, alarm table
#     (0.001 / 0.29 / 0.94 / 0.95). Compute P(Burglary | Alarm) and
#     P(Burglary | Alarm, Earthquake). Which is larger, and by how much?
#
# F2. [CHECK] A -> B -> C, all binary. Show that observing B makes C
#     independent of A, by computing both numbers.
#
# F3. [CHECK] H is the hypothesis with a cause A and an effect B. Show that
#     revealing B changes nothing unless B is observed.
#
# F4. [CHECK] Same graph. Observe B true. Does P(H) go up or down, and does
#     P(A) move as well? Explain the path the information took.


# =====================================================================
# G. Things the library should refuse
# =====================================================================
# For each: trigger it, read the error, and say whether you agree it should
# be an error at all.

# G1. Add a parent to a node that already has a CPD.
# G2. Set a prior on a node that has causes.
# G3. Create a cycle.
# G4. A constitutive edge into an ordinary (non-definitional) node.
# G5. Give a CPD whose rows do not sum to 1.
# G6. Ask for a posterior on a graph where one node has no CPD.


# =====================================================================
# H. No right answer yet
# =====================================================================

# H1. [ARGUE] A "leaky AND": the conclusion follows from its conjuncts, but
#     the rule fails 5% of the time, so P(effect | all conjuncts) = 0.95 while
#     P(effect | any conjunct false) = 0. Is that node definitional or causal?
#     Should the library let a Definitional node have a table that is not all
#     0s and 1s?
#
# H2. [ARGUE] You want a node that is observable only sometimes — in some runs
#     the instrument exists, in others it does not. How would you model that
#     with what exists today? What is missing?
#
# H3. [ARGUE] Model mutual exclusivity among the three suspects WITHOUT using
#     a definitional node. What did you lose?
#
# H4. [ARGUE] Sketch the API you would want for a gating edge: G gates the
#     A -> H edge, so that A influences H only when G holds. Where do the
#     numbers live, and what does it look like at the call site?
