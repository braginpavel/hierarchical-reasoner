"""The observation already contains the latest public feedback, exactly once."""


def recurrent_input(bridge, observation, previous=None, reward=None):
    """Frame the last completed action before the current Goal/Output/Feedback.

    Keep raw observation tokens separate for the decoder and public transcript.
    The EOS between fields also prevents cross-boundary tokenizer merges.
    """
    if previous is None:
        if reward is not None:
            raise ValueError("reward without an executed action")
        return observation
    if reward is None:
        raise ValueError("missing public reward")
    return bridge.tokens(f"Previous action {previous}\nReward {reward}\n") + observation


def decision_input(bridge, observation, previous_row):
    if previous_row is None:
        return recurrent_input(bridge, observation)
    return recurrent_input(
        bridge, observation, previous_row.menu[previous_row.action], previous_row.reward
    )
