"""Lexical stopword and filler filter for the Trend Scout topic vocabulary.

No topic list is hand-picked here. This module only removes function words,
generic adjectives/verbs, pure numbers/years, YouTube boilerplate and filler.
"""

DOMAIN_ACRONYMS = frozenset(
    "pc ai tv vr ar 3d 4k 8k 5g os dj ui ux hd fps rpg diy".split()
)

STOPWORDS = frozenset(
    """
    a an the and or but if then than so as of to in on at for with from by as into
    about over under after before out off down up again further once here there
    when where why how all any both every
    each few more most other some such no nor not only own same too very can will
    just should now is are was were be been being have has had do does did done doing am
    i you your yours yourself yourselves he him his himself she her hers herself it
    its itself we us our ours ourselves they them their theirs themselves what which
    who whom whose this that these those would could might must shall may
    get got getting make made making use used using take took taken taking give gave
    given giving go went gone going come came coming say said saying see saw seen
    seeing know knew known knowing think thought thinking want wanted wanting need
    needed needing look looked looking find found finding tell told telling ask
    asked asking try tried trying keep kept keeping let put mean meant meaning become
    became becoming leave left leaving feel felt feeling seem seemed bring brought
    begin began start started show showed watch watched watching run ran move moved
    happen happened write wrote read call called change changed buy bought pay paid
    sell sold send sent build built stay stayed fall fell cut reach kill remain
    suggest raise pass require report decide pull return explain hope develop carry
    break receive agree support hit produce eat cover catch draw choose cause point
    listen realize place close involve increase reduce
    good bad big small high low fast slow new old best top full free cheap pro max
    ultra mini plus real great awesome amazing cool nice perfect complete entire
    whole different similar various several simple easy hard quick quickly long
    little large huge tiny absolute totally actually really literally basically
    definitely probably maybe often always never ever sometimes usually already
    still yet even almost enough quite rather pretty bit lot lots
    better best worse worst worth super stop play world challenge feature features
    buying building ultimate next end clean problem ideas online
    back time day days week weeks month months year years life work working today
    tomorrow yesterday tonight morning afternoon evening night hour hours minute
    minutes second seconds moment weekend daily weekly monthly annual
    buy price under over vs part video videos short shorts youtube viral trending
    fyp official live stream vlog channel subscribe review reviews unboxing
    comparison guide tips tricks test fix update series explained tutorial
    2024 2025 2026
    people person thing things stuff way ways guy guys man woman men women kid kids
    first last two one three
    also etc via per within without during since until while although though because
    however therefore instead besides toward towards upon among between through
    across around behind beside beyond near far away inside outside above below
    along against except minus
    don dont doesnt didnt isnt arent wasnt werent wont cant couldnt shouldnt wouldnt
    havent hasnt hadnt im ive id ill youre youve youd weve theyve theyre theres thats
    whats whos lets gonna wanna gotta kinda sorta lol lmao omg
    shortsfeed shortsvideo shortsvideos foryou foryoupage subscribed subscriber
    subscribers like likes liked comment comments commented share shares shared
    follow follows following notification notifications bell click link links
    description bio episode ep pt playlist content creator creators youtuber
    youtubers reels reel tiktok instagram facebook twitter twitch podcast trailer
    teaser promo giveaway merch sponsor sponsored patreon discord trend trends
    trendingvideo
    black white red blue green air gen mode light core smart power body card news indian india amazon money hacks office design life style world super mega hyper extra next open close start stop play watch check look see need want know think feel right left hard easy simple quick daily weekly monthly
    tip trick hack serie series secret idea product setting hand system case window windows summer app
    """.split()
)

_SHORT_PLURAL_MAP = {
    "pcs": "pc",
    "gpus": "gpu",
    "builds": "build",
}


_PROTECTED_TOKENS = frozenset(
    {"series", "windows", "news", "lens", "fps", "ios", "macos", "asus", "ryzen", "fitness", "wireless"}
)


def canonicalize_topic_token(token: str) -> str:
    """Fold simple regular plurals while preserving protected endings."""
    value = str(token or "").strip().lower()
    if not value:
        return value
    if value in _PROTECTED_TOKENS:
        return value
    if value in _SHORT_PLURAL_MAP:
        return _SHORT_PLURAL_MAP[value]
    if len(value) <= 3:
        return value
    if value.endswith(("ss", "us", "is")):
        return value
    if value.endswith("s") and not value.endswith("ss"):
        return value[:-1]
    return value
