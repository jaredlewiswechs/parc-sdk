"""
PARC Engine SDK — Quickstart Example

This script demonstrates:
1. How to import the PARC engine
2. How to evaluate a student response → [c, m, f, k]
3. How to update a student's cognitive state over time
4. How to run multi-step learning simulation
"""

from parc_sdk import evaluate_response, update_state


# ----------------------------------------------------
# Initial student state (foggy + misconception-heavy)
# ----------------------------------------------------
state = {
    "c": 0.10,   # correctness
    "m": 0.70,   # misconception strength
    "f": 0.20,   # fog
    "k": 0.40    # confidence
}

print("\nInitial PARC state:", state)


# ----------------------------------------------------
# 1. Evaluate student response (civics example)
# ----------------------------------------------------
response = "The president makes the laws."

obs = evaluate_response("separation_of_powers", response)

print("\nEvaluation of student answer:")
print(obs)


# ----------------------------------------------------
# 2. Update cognitive state
# ----------------------------------------------------
new_state = update_state(state, obs)

print("\nUpdated state after learning step:")
print(new_state)


# ----------------------------------------------------
# 3. Try a correct answer to show change
# ----------------------------------------------------
response2 = "Congress makes the laws."

obs2 = evaluate_response("separation_of_powers", response2)
final_state = update_state(new_state, obs2)

print("\nEvaluation of corrected answer:")
print(obs2)

print("\nFinal PARC state after correction:")
print(final_state)

