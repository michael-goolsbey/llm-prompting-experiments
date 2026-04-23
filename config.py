# Stores the shared configuration for the prompting experiments, including
# model settings, output settings, experiment inputs, and few-shot examples.

import os

# Sets the API model and request behavior used across the project.
MODEL = os.getenv("OPENAI_MODEL", "gpt-5.2")
TEMPERATURE = 0.0
MAX_TOKENS = 200
TIMEOUT_S = 30.0
MAX_RETRIES = 5
VERBOSE_RETRIES = False   # Set True to print retry logs.

# Defines the output file where the final experiment report is saved.
RESULTS_FILE = "experiment_results.txt"

# Lists the review URLs used for the sentiment classification task.
SENTIMENT_REVIEW_URLS = [
    "https://www.ign.com/articles/iron-lung-review-markiplier",
    "https://www.polygon.com/paranormasight-mermaids-curse-review-switch/",
    "https://www.pcgamer.com/games/fps/concord-review/",
]

# Provides labeled examples for the few-shot version of the sentiment prompt.
FEWSHOT_SENTIMENT_EXAMPLES = [
    (
        'Text: "This pillow is wonderful, it feels like I am floating on a cloud!"',
        "Label: positive",
    ),
    (
        'Text: "The pillow sucks. It arrived late, it is lumpy, and the feathers are poking me."',
        "Label: negative",
    ),
    (
        'Text: "It\'s a pillow. What do you want me to say? I slept on it fine."',
        "Label: neutral",
    ),
]

# Lists the reasoning problems used in the second experiment task.
REASONING_PROBLEMS = [
    (
        "A fish's head is 3 centimeters long. Its tail is the same length as the head "
        "plus half the body. The body is as long as the head and tail together. "
        "How long is the fish?"
    ),
    (
        "You have 20 red and 20 blue socks mixed in a drawer. If you must pull two socks "
        "at a time in the dark, what's the minimum number of pulls to ensure a matching pair?"
    ),
    (
        "A group of people collects $529. If each person contributes an amount in dollars "
        "equal to the total number of people in the group, how many people are in the group?"
    ),
]

# Provides labeled examples for the few-shot reasoning prompt.
FEWSHOT_REASONING_EXAMPLES = [
    (
        'Problem: "If 5 pencils cost $10, how much do 3 pencils cost?"',
        "Answer: $6",
    ),
    (
        'Problem: "Mike has 10 apples. He gives 4 to Brad and then eats half of his '
        'remaining apples. Now how many apples does Mike have?"',
        "Answer: 3 apples",
    ),
    (
        'Problem: "What word becomes shorter when you add two letters to it?"',
        "Answer: Short",
    ),
]

# Names the prompting techniques used for both experiment tasks.
TECHNIQUES = ["zero-shot", "few-shot", "cot", "roleplay"]
