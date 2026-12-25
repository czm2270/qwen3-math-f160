"""Deterministic structural cues for sampling English maths prompts.

No answers, predictions, model calls or corpus statistics are needed. The
features describe surface forms. In particular, 'steps' is an ordinal cost
estimate (1..6), and 'distractor' flags possible extraneous quantities only.
"""
import re
import unicodedata


def _words(pattern):
    return re.compile(r"(?<![a-z])(?:" + pattern + r")(?![a-z])")


_TRANS = str.maketrans({"−": "-", "–": "-", "‑": "-", "‐": "-", "×": "*",
                        "·": "*", "÷": "/", "⁄": "/", "’": "'", "％": "%"})
_FRAC = re.compile(r"\\[dt]?frac\s*\{\s*(\d+(?:\.\d+)?)\s*\}\s*\{\s*(\d+(?:\.\d+)?)\s*\}")
_LATEX = re.compile(r"\\(?:text|mathrm|operatorname|textrm)\s*\{([^{}]+)\}")
_OP = re.compile(r"\\(?:times|cdot|div)\b")
_MATH_DOLLARS = re.compile(r"(?<!\\)\$([^$\n]+?)\$(?!\w|\.\d)")
_DEC = r"(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
_DIGIT = re.compile(_DEC + r"(?:[eE][+-]?\d+|(?:st|nd|rd|th)\b)?")
_ONES = r"one|two|three|four|five|six|seven|eight|nine"
_SMALL = _ONES + r"|zero|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen"
_TENS = r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety"
_BASE = rf"(?:(?:{_TENS})(?:[- ](?:{_ONES}))?|{_SMALL})"
_SCALE = r"hundred|thousand|million|billion|dozen"
_SPELLED = _words(
    rf"(?:{_BASE}|a)\s+(?:{_SCALE})(?:\s+(?:and\s+)?{_BASE}(?:\s+(?:{_SCALE}))?){{0,3}}"
    rf"|{_BASE}[- ](?:halves|quarters?|thirds?|fourths?|fifths?|sixths?|sevenths?|eighths?|ninths?|tenths?)"
    rf"|{_BASE}|half|quarter|twice|double|triple|thrice|dozen"
)
_MULTIPLIER = _words(r"twice|double[ds]?|triple[ds]?|thrice|dozen|half|quarter")
_PERCENT = _words(r"per\s*cent(?:age)?")
_RATIO = _words(
    r"percent(?:age)?|per\s+cent|ratio|proportion(?:al(?:ly)?)?|rates?|per|each|apiece|"
    r"(?:for\s+)?every\s+#|out\s+of\s+#|#\s*(?:times|of)\b|"
    r"mph|kph|km/h|m/s|#\s*:\s*#(?!\s*(?:am|pm))"
)
_UNIT_FAMILIES = (
    r"millimet(?:er|re)s?|centimet(?:er|re)s?|met(?:er|re)s?|kilomet(?:er|re)s?|"
    r"inches|inch|feet|foot|yards?|miles?|mm|cm|km|ft|yd|mi",
    r"milligrams?|kilograms?|grams?|pounds?|ounces?|tons?|tonnes?|kg|mg|lbs?|oz",
    r"gallons?|lit(?:er|re)s?|millilit(?:er|re)s?|cups?|pints?|quarts?|ml",
    r"seconds|minutes?|hours?|days?|weeks?|months?|years?|secs?|mins?|hrs?",
    r"dollars?|cents?|pence|euros?|yen|usd|eur|gbp|dimes?|nickels?|pennies|rupees?",
    r"degrees?|celsius|fahrenheit|mph|kph",
)
_MEASURES = _words("|".join(_UNIT_FAMILIES))
_ABBREV = re.compile(r"#\s*(?:m|g|l|h|s)(?![a-z])")
_MONEY = re.compile(r"[$€£¥₹]\s*#|#\s*(?:¢|°)")
_CONVERT = _words(r"convert(?:ing|ed|s)?|conversion|express(?:ed)?\s+in")
_RELATIONS = tuple(_words(p) for p in (
    r"add(?:s|ed|ing|ition)?|plus|sum|total|altogether|in all|combined|together|gain(?:s|ed)?|receiv(?:es?|ed)|buys?|bought|earned|more than",
    r"subtract(?:s|ed|ing)?|minus|left|remain(?:s|ed|ing)?|difference|sold|sells?|lost|gave|gives?|spent|spends?|less than|fewer than|removed|used",
    r"multipl(?:y|ies|ied)|product|times|each|per|every|apiece|rows? of|groups? of|packs? of|boxes? of",
    r"divid(?:e|es|ed|ing)|quotient|split|equally|evenly|shared|distributed|average|mean",
    r"percent(?:age)?|ratio|fraction|proportion|discount(?:ed)?|interest|tax|commission|markup|probability",
    r"area|perimeter|volume|diameter|radius|circumference|square[ds]?|cube[ds]?",
))
_STAGES = _words(r"then|afterwards?|subsequently|next|finally|later|followed by|another")
_CHANGE_RATE = _words(r"discount(?:ed)?|off|tax|markup|interest|depreciat\w*|increas\w*|decreas\w*|reduc\w*")
_GOAL = _words(r"how (?:many|much|long|far|fast|old)|what|which|find|determine|calculate|compute|solve for")
_INVERSE = _words(
    r"original(?:ly)?|initial(?:ly)?|starting (?:amount|number|price|balance|value|quantity)|"
    r"at (?:the )?(?:beginning|start|outset)|to (?:begin|start) with|(?:begin|start)(?:s|ed)? with|"
    r"(?:had|have|was|were|cost|paid|price|amount|number|balance)\b[^.?!]{0,36}\bbefore|"
    r"before (?:the )?(?:discount|sale|tax|increase|decrease|change)|"
    r"(?:find|determine|calculate|what (?:is|was)) (?:the )?(?:missing|unknown) (?:number|value|term)"
)
_INVERSE_NUMBER = _words(r"of (?:what|which|a|the) number|what (?:number|amount) (?:is|was|when|must)")
_IRRELEVANT = _words(r"irrelevant|unrelated|does not affect|has no effect on|not relevant to|not needed to")
_AGE = _words(r"#[- ]years?[- ]old|aged #|age of #")
_AGE_GOAL = _words(r"age[ds]?|older|younger|years?|how old|months?|birthday|born|ago")
_YEAR = re.compile(r"(?<![\w$.,])(?:19|20)\d\d(?!\w|[.,]\d|\s*%)")
_WHEN = re.compile(r"\b(?:in|during)\s+$")
_TIME_GOAL = _words(r"when|time|years?|dates?|days?|duration|months?|weeks?|since|until|ages?|ago|old|later")
_CLOCK = re.compile(r"(?<!\d)(?:[01]?\d|2[0-3]):[0-5]\d(?:\s*[ap]\.?m\.?)?(?!\d)")
_ARITH = re.compile(r"(?:#|[)])\s*[-+*/^x]\s*(?=[(#])")
_WORD_COUNT = re.compile(r"[a-z]+(?:'[a-z]+)?|#")
_SPACE = re.compile(r"\s+")
_FRACTION = re.compile(r"(?:#\s+)?#/#")
_COMPARISON = _words(r"more than|less than|fewer than|as many|as much")


def _normalize(question):
    text = unicodedata.normalize("NFKC", question).casefold().translate(_TRANS)
    text = _MATH_DOLLARS.sub(r"\1", text).replace(r"\$", "$").replace(r"\%", "%")
    text = _LATEX.sub(r"\1", text)
    text = _FRAC.sub(r"\1/\2", text)
    text = _OP.sub(lambda m: "/" if m[0] == r"\div" else "*", text)
    return _SPACE.sub(" ", text).strip()


def features(question: str) -> dict:
    """Return JSON scalars for an English question, without consulting a label."""
    if not isinstance(question, str):
        raise TypeError("question must be a string")
    text = _normalize(question)
    # Ratios such as 3:20 and times such as 3:20 pm can look alike.
    as_clock = "ratio" not in text and bool(_CLOCK.search(text))
    clockless = _CLOCK.sub("#", text) if as_clock else text
    masked = _DIGIT.sub("#", clockless)
    template = _SPELLED.sub("#", masked)
    # A numeric fraction counts as one written quantity. Preserve its shape for dedup.
    counted = _FRACTION.sub("#", template)
    n = counted.count("#")
    words = len(_WORD_COUNT.findall(template))
    multi = bool(_MULTIPLIER.search(text))
    pct = "%" in template or bool(_PERCENT.search(template))
    rate = bool(pct or multi or _RATIO.search(template))
    units = bool(_MEASURES.search(template) or _ABBREV.search(template)
                 or _MONEY.search(template) or as_clock)
    goal = None
    for hit in _GOAL.finditer(template):
        goal = hit.start()
    tail = template[goal:] if goal is not None else template.rsplit(". ", 1)[-1]
    # An initial quantity as a given is common even in forward problems.
    target = tail.split(" if ", 1)[0].split(" given ", 1)[0]
    reverse = bool(_INVERSE.search(target) or _INVERSE_NUMBER.search(template))
    distractor = bool(_IRRELEVANT.search(template))
    if goal is not None and n >= 3:
        context = template[:goal]
        if _AGE.search(context) and not _AGE_GOAL.search(tail):
            distractor = True
        if not _TIME_GOAL.search(tail):
            years = list(_YEAR.finditer(text))
            if len(years) == 1 and _WHEN.search(text[:years[0].start()]):
                distractor = True

    flags = [bool(p.search(template)) for p in _RELATIONS]
    flags[2] |= multi
    flags[4] |= pct
    ops = sum(flags)
    # Several weak cues often describe one operation. Bound their joint
    # contribution by the number of available quantities and avoid treating
    # a long unstructured list of numbers as a multi-step chain.
    transitions = min(2, len(_STAGES.findall(template)))
    evidence = ops + transitions + int(bool(_COMPARISON.search(template) and flags[0] and flags[1]))
    usable = max(1, n - int(distractor))
    steps = max(1, min(usable - 1, evidence))
    if pct and _CHANGE_RATE.search(template):
        steps = max(steps, 2)
    if units and _CONVERT.search(template) and ops:
        steps = max(steps, 2)
    explicit = len(_ARITH.findall(counted))
    steps = min(6, max(steps, explicit))
    return {"steps": steps, "units": units, "reverse": reverse, "distractor": distractor,
            "rate": rate, "template": template, "numbers": n, "ops": ops, "words": words}
