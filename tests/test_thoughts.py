"""A clip keeps the words that its sentences need."""

import pytest

from core.review import word_checks
from core.sponsors import advert_lines
from core.thoughts import also_kept, whole_thoughts


def lines(*texts, seconds=2.0):
    return [
        {"start": n * (seconds + 0.2), "end": n * (seconds + 0.2) + seconds, "text": text}
        for n, text in enumerate(texts)
    ]


FILL = ["We talked about the weather.", "I had some coffee."]
AFTER = ["Thank you for coming.", "The next guest is here."]


@pytest.mark.parametrize(
    ("said", "kept", "wanted"),
    [
        # The condition. This is the clip that Relent really made in Prompt 49.
        (
            [
                "And I really fundamentally believe that: is that",
                "if I can be really smart about",
                "which problems I choose to focus on.",
                "I'll make the difference.",
            ],
            [3],
            [0, 1, 2, 3],
        ),
        (["Are you happy with it?", "Well", "not at all."], [2], [0, 1, 2]),
        (["Who won the race?", "Anna won it by a second."], [0], [0, 1]),
        (["Quit your job today.", "But only with two years of savings."], [0], [0, 1]),
        (["Talent always wins.", "Sometimes it does not."], [0], [0, 1]),
        (["Meet Doctor Blake.", "He went to prison."], [1], [0, 1]),
        (["My boss used to tell me this.", "Women cannot lead."], [1], [0, 1]),
        (["I pay no taxes.", "Of course I am joking."], [0], [0, 1]),
        (["The second way is", "to outwork everybody."], [1], [0, 1]),
        (["Some people think that it is easy.", "You will need ten years."], [0], [0, 1]),
        # "And I never have" sounds like an answer to whatever is kept before it.
        (["I swore that I would never race again.", "And I never have."], [1], [0, 1]),
        # Only with the "if" this is true.
        (
            ["If the food was good, the room filled up.", "People would tell all their friends."],
            [1],
            [0, 1],
        ),
        (["The farmers had a good rule.", "900 years before the first book."], [1], [0, 1]),
        # He plays another person.
        (["My uncle went, oh, lovely to meet you.", "I would love a tiny sandwich."], [1], [0, 1]),
        # This is only the end of a sentence.
        (["The rope breaks in two.", "Probably near the middle."], [1], [0, 1]),
        (["We never sang together.", "Aside from one evening in Rome."], [0], [0, 1]),
        # Nothing is missing here.
        (["I moved to Berlin.", "I found a job in a bakery."], [1], [1]),
        (["I moved to Berlin.", "I found a job in a bakery."], [0], [0]),
    ],
)
def test_the_needed_line_is_added(said, kept, wanted):
    video = lines(*FILL, *said, *AFTER)
    new, added = whole_thoughts(video, [n + 2 for n in kept])
    assert [n - 2 for n in new] == wanted
    assert set(added) == set(new) - {n + 2 for n in kept}


def test_a_story_that_is_too_long_is_not_announced():
    story = ["I ran for the plane again and again that year in Europe."] * 12
    video = lines(
        *story, "And I'm telling you that story.", "Hard work alone wins nothing.", "Rest matters."
    )
    for number, line in enumerate(video):
        line["start"], line["end"] = number * 9.0, number * 9.0 + 8
    new, _ = whole_thoughts(video, [12, 13, 14])
    assert new == [13, 14]


def test_a_clip_does_not_grow_without_a_limit():
    video = lines(*["He said it again and nobody knew why."] * 60, seconds=6.0)
    kept = [30, 31, 32]
    new, _ = whole_thoughts(video, kept)
    assert set(kept) <= set(new) and len(new) - len(kept) <= 3
    assert whole_thoughts(video, []) == ([], {})


def test_the_user_reads_why_a_passage_is_longer():
    video = lines("Who won?", "Anna won it by a second.", "Good night.")
    text = also_kept(0, 4.5, video, {0: "the question before it"})
    assert text == ". Made longer to keep the question before it"
    assert also_kept(4.3, 7, video, {0: "the question before it"}) == ""


def test_a_lost_condition_is_also_found_in_edits_by_hand():
    video = lines("Listen to me.", "If I can be smart about it.", "I'll make the difference.")
    [(line, text)] = word_checks([0, 1, 2], [0, 2], video)
    assert line == 1 and "smart about it" in text


def test_a_claim_keeps_the_question_that_doubts_it():
    said = ["Somebody posted that you hit the whole crew.", "True or not true?", "Not true at all."]
    video = lines(*FILL, *said, "I liked them very much.", *AFTER)
    assert whole_thoughts(video, [2])[0][:3] == [2, 3, 4]


def test_a_host_who_prepares_a_question_keeps_the_answer_of_the_guest():
    said = [
        (0, "I read that you never sleep before a race."),
        (0, "Do you still do that today?"),
        (0, "Because I could not."),
        (1, "No, I sleep nine hours and I always did."),
        (1, "My brother has a farm."),
    ]
    video = lines(*[text for _, text in said], *AFTER)
    for line, (who, _) in zip(video, said, strict=False):
        line["speaker"] = who
    assert whole_thoughts(video, [0])[0] == [0, 1, 2, 3]
    # One person who asks and answers alone is not an interview.
    for line in video:
        line["speaker"] = 0
    assert whole_thoughts(video, [0])[0] == [0]


ADVERT = [
    "With FreshBox.",
    "You get meals delivered right to your doorstep.",
    "I like the soup.",
    "Go to freshbox.com/show and use code SHOW for ten percent off your first box.",
]


def test_an_advert_is_left_out():
    story = ["I met him at a party.", "We laughed for an hour."]
    video = lines(*story, *ADVERT, "Then I went home by train.", "It was a good night.")
    assert advert_lines(video) == {2, 3, 4, 5}
    assert whole_thoughts(video, [0, 1, 2])[0] == [0, 1]
    # A clip about the advert is what the user asked for.
    assert whole_thoughts(video, [3, 4, 5])[0][-3:] == [3, 4, 5]


def test_a_talk_about_business_is_no_advert():
    video = lines(
        "We gave everybody a free trial.",
        "Then I bought the name shop.com for ten dollars.",
        "Our prices were 20 percent lower.",
    )
    assert advert_lines(video) == set()


def test_a_cut_of_a_few_words_is_not_made():
    video = lines("I moved to Berlin.", "Snow was falling.", "I found a job in a bakery.", *AFTER)
    kept, why = whole_thoughts(video, [0, 2])
    assert kept == [0, 1, 2] and why == {1: "the few words between"}


def test_a_claim_with_a_long_exception_is_left_out():
    said = ["Anna was kind to me.", "Anna taught me a song.", "We never met again."]
    video = lines(*FILL, *said, "Aside from a whole summer in Rome.")
    assert whole_thoughts(video, [2, 3, 4])[0] == [2, 3, 4, 5]
    video[5]["end"] += 60
    assert whole_thoughts(video, [2, 3, 4])[0] == [2, 3]


def test_what_the_speaker_says_himself_is_no_quote():
    video = lines(*FILL, "And I always say they were tired.", "Anna Berg and Tom Berg.", *AFTER)
    assert whole_thoughts(video, [3])[0][0] == 3
