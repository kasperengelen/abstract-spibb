"""
    MIT License

    Copyright (c) 2025 ANONYMISED

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
"""

import json
from pathlib import Path


def step_1_annotate_with_scores(in_file: Path, out_file: Path):
    """
         This labels that states with scores. The expects a "score_*" label in the "lab" attribute.
    """
    data = read_from_json(file=in_file)

    for state in data:
        score_label = [label for label in state["lab"] if label.startswith("score_")][0]
        if "neg" not in score_label:
            score = int(score_label.split("_")[1])
        else:
            score_label = score_label.replace("_neg", "")
            score = -int(score_label.split("_")[1])
        state["score"] = score

    save_to_json(file=out_file, data=data)


def step_2_annotate_successor_meanings(in_file: Path, out_file: Path):
    """
        Label successor states with meanings (i.e., which action the stochastic opponent decided to play).
    """
    data = read_from_json(file=in_file)

    # add meaning to successors
    for state in data:
        for choice in state["c"]:
            for successor in choice["succ"]:
                succ_prob = successor["prob"]
                if "pScissors" in succ_prob:
                    meaning = "playScissors"
                elif "pPaper" in succ_prob:
                    meaning = "playPaper"
                elif "pRock" in succ_prob:
                    meaning = "playRock"
                elif succ_prob == "1":
                    meaning = "selfLoop"
                else:
                    raise ValueError(f"Error: invalid probability '{succ_prob}'")

                successor["meaning"] = meaning

    save_to_json(file=out_file, data=data)

def step_3_annotate_with_rewards(in_file: Path, out_file: Path):
    """
        Given an MDP where each state is labelled with a score, this will label actions with rewards.
        That reward is just the delta between the current score and successor score.
    """
    data = read_from_json(file=in_file)

    state_id_to_score: dict[int, int] = dict()

    # retrieve the score for each state
    for state in data:
        state_score = state["score"]
        state_id = state["id"]
        state_id_to_score[state_id] = state_score

    # now we assign rewards to successors
    for state in data:
        state_id = state["id"]
        state_score = state_id_to_score[state_id]
        for choice in state["c"]:
            for successor in choice["succ"]:
                successor_id = successor["id"]
                successor_score = state_id_to_score[successor_id]
                successor["score"] = successor_score
                successor_reward = successor_score - state_score
                successor["rew"] = successor_reward


    save_to_json(file=out_file, data=data)


def get_choice_meaning(successor_reward: int, successor_meaning: str):
    """
        Determine the meaning of a choice. The meaning of the successor state (i.e., what the stochastic opponent
        decided the play) and the reward (i.e., whether the player won/lost against the stochastic opponent) will
        be used to determined which action the player played.
    """
    assert isinstance(successor_reward, int)
    assert successor_reward in {-1, 0, 1}, (f"Error: successor_reward must be either -1, 0, or 1. "
                                            f"Got '{successor_reward}'")

    assert isinstance(successor_meaning, str)
    assert successor_meaning in {"playRock", "playScissors", "playPaper"}, \
        f"Error: unknown meaning '{successor_meaning}'"

    return {
        "playRock": {  # opponent plays rock
            -1: "chooseScissors",
            0: "chooseRock",
            1: "choosePaper"
        },
        "playScissors": {  # opponent plays scissors
            -1: "choosePaper",
            0: "chooseScissors",
            1: "chooseRock"
        },
        "playPaper": {  # opponent plays paper
            -1: "chooseRock",
            0: "choosePaper",
            1: "chooseScissors"
        }
    }[successor_meaning][successor_reward]


def step_4_annotate_with_meaning(in_file: Path, out_file: Path):
    data = read_from_json(file=in_file)

    for state in data:
        for choice in state["c"]:
            if len(choice["succ"]) == 1:
                choice["meaning"] = "selfLoop"
            else:            
                choice_meaning = None
                for succ in choice["succ"]:
                    if choice_meaning is None:
                        # retrieve meaning
                        choice_meaning = get_choice_meaning(successor_reward=succ["rew"], successor_meaning=succ["meaning"])
                    else:
                        new_choice_meaning = get_choice_meaning(successor_reward=succ["rew"], successor_meaning=succ["meaning"])
                        # sanity check: all successors should suggest the same choice meaning
                        assert choice_meaning == new_choice_meaning, f"Error. Founding two meanings: '{choice_meaning}' and '{new_choice_meaning}'"
                choice["meaning"] = choice_meaning

    save_to_json(file=out_file, data=data)


def step_5_fix_actions(in_file: Path, out_file: Path):
    """
        After instantiating the RPS prism file, some states have three choices (rock, paper, scissor)
        while some terminal states only have a self-loop.

        This function will triple the self-loop choices, in order to ensure that all states have the same 
        amount of choices.
    """
    data = read_from_json(file=in_file)

    for state in data:
        if len(state["c"]) == 3:
            continue

        # sanity check
        assert len(state["c"]) == 1

        # copy three times
        state["c"] = [state["c"][0], state["c"][0], state["c"][0]]

    save_to_json(file=out_file, data=data)


# def step_6_remove_determinism(in_file: Path, out_file: Path):
#     data = read_from_json(file=in_file)
#
#     for state in data:
#         state_id = state["id"]
#         for choice in state["c"]:
#             choice_id = choice["id"]
#             for successor in choice["succ"]:
#                 successor_id = successor["id"]
#                 if successor["prob"] == "1":
#                     successor["prob"] = f"p_dummy_{state_id}_{choice_id}_{successor_id}"
#
#     save_to_json(file=out_file, data=data)


def save_to_json(file: Path, data: list[dict]):
    with open(file, 'w') as out_file:
        json.dump(fp=out_file, obj=data, indent=4)


def read_from_json(file: Path) -> list[dict]:
    with open(file, 'r') as in_file:
        return json.load(fp=in_file)


def sanity_check_most_recent(in_file: Path, depends_on_choice: bool):
    """
        Check that the "most recent" attribute of a state is correctly updated.

        If depends_on_choice is True,
            check that the "most recent" of the successor corresponds with the meaning of the choice
        else
            check that the "most recent" of the successor corresponds with the meaning of the transition.
    """
    data = read_from_json(file=in_file)

    state_to_most_recent: dict[int, str] = dict()
    for state in data:
        state_id = state["id"]
        most_recent_label = [lab for lab in state["lab"] if lab.startswith("most_recent_")][0]
        state_to_most_recent[state_id] = most_recent_label.replace("most_recent_", "")

    # print(state_to_most_recent)

    for state in data:
        for choice in state["c"]:
            choice_meaning = choice["meaning"].replace("choose", "").lower()
            if choice_meaning == "selfloop":
                continue

            for succ in choice["succ"]:
                transition_meaning = succ["meaning"].replace("play", "").lower()
                successor_state_meaning = state_to_most_recent[succ["id"]]

                if depends_on_choice:
                    assert successor_state_meaning == choice_meaning, f"{successor_state_meaning} != {choice_meaning}"
                else:
                    assert successor_state_meaning == transition_meaning, f"{successor_state_meaning} != {transition_meaning}"


def main():
    # for case in ["a", "b", "c"]:
    for case in ["c"]:
        print(f"Running {case}.")
        step_1_annotate_with_scores(in_file=Path(f"./rock_paper_scissors_{case}.json"),
                                    out_file=Path(f"./case_{case}_after_step_1_with_scores.json"))
        step_2_annotate_successor_meanings(in_file=Path(f"./case_{case}_after_step_1_with_scores.json"),
                                           out_file=Path(f"./case_{case}_after_step_2_with_successor_meanings.json"))
        step_3_annotate_with_rewards(in_file=Path(f"./case_{case}_after_step_2_with_successor_meanings.json"),
                                     out_file=Path(f"./case_{case}_after_step_3_with_rewards.json"))
        step_4_annotate_with_meaning(in_file=Path(f"./case_{case}_after_step_3_with_rewards.json"),
                                     out_file=Path(f"./case_{case}_after_step_4_with_choice_meanings.json"))
        step_5_fix_actions(in_file=Path(f"./case_{case}_after_step_4_with_choice_meanings.json"),
                           out_file=Path(f"./case_{case}_after_step_5_with_three_actions.json"))

        # step_6_remove_determinism(in_file=Path(f"./case_{case}_after_step_5_with_three_actions.json"),
        #                           out_file=Path(f"./case_{case}_after_step_6_no_det.json"))

        sanity_check_most_recent(in_file=Path(f"./case_{case}_after_step_5_with_three_actions.json"), depends_on_choice=True)


if __name__ == "__main__":
    main()
