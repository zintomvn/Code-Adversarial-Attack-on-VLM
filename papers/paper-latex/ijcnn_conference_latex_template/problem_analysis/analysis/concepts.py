"""Concepts of the 20 target images, used by figures/gen_fig_problem_analysis_v2.py.

Each entry is (type, pattern): O main object, A attribute, V action, C accompanying object, S scene.
The main object is the entity named in the clean-target captions of all three VLMs. The other concepts
were collected from the clean-target captions; synonyms and word forms were added after reading captions of
both image types. A concept is tested for one VLM only when both
other VLMs mention it on the clean target, so the tested VLM does not define its own concepts.
"""

CONCEPTS = {
 0: [("O",r"dogs?"),("A",r"black[- ]and[- ]white"),("A",r"red"),("V",r"(bit(es?|ing)|chew(s|ing)|tug(s|ging)|gnaw\w*)"),("C",r"(person|someone|hands?|lap)"),("C",r"(toy|toothbrush)"),("A",r"play\w*"),("V",r"(held|holds?|holding)")],
 1: [("O",r"(skiers?|hikers?)"),("A",r"(group|four)"),("V",r"(prepar\w+|adjust\w*|paus\w+|wait\w*)"),("C",r"(gear|equipment|skis|poles)"),("S",r"(snow|snowy|snow-covered|winter|wintry)"),("S",r"(forest|forested|woods|wooded|trees)"),("S",r"(slopes?|mountains?|mountainous|trail)")],
 2: [("O",r"(man|person)"),("A",r"bearded|beard"),("A",r"white"),("V",r"(sleep\w*|nap\w*)"),("C",r"(cats?|kittens?)"),("C",r"pillows?"),("C",r"(blankets?|covers|covered)"),("S",r"(bed|bedding)")],
 3: [("O",r"(scissors|shears)"),("A",r"(rusty|rusted)"),("A",r"(green|lush|greenery)"),("C",r"(plants?|foliage|vegetation|greenery|leaves)"),("C",r"(tools?|bolts?|sickle|trowel|knife|knives|screwdrivers)"),("S",r"(garden|gardening|greenhouse)"),("V",r"(lie|lies|lying|sits?|rests?|resting)")],
 4: [("O",r"cat"),("A",r"tabby"),("A",r"wooden"),("V",r"(sits?|sitting|lounges|lounging)"),("V",r"(star(es|ing)|gaz(es|ing)|looking|looks|peers|peeks)"),("C",r"chairs?"),("C",r"table"),("S",r"(room|living room|indoors?|home)")],
 5: [("O",r"(donuts?|doughnuts?)"),("A",r"(assorted|various|variety)"),("V",r"(sits?|seated|sitting|at a (\w+ )?table)"),("C",r"(person|people|child|man|woman)"),("C",r"tables?"),("C",r"(holes|pastries|baked goods)")],
 6: [("O",r"elephants?"),("A",r"(lush|green)"),("V",r"(rides?|riding)"),("C",r"(people|person|family|tourists?|man|men|woman|children|child)"),("S",r"(forest|jungle|foliage|greenery|forested|tropical)")],
 7: [("O",r"buildings?"),("C",r"church"),("A",r"(colorful|pastel)"),("A",r"european"),("A",r"narrow"),("C",r"balcon(y|ies)"),("C",r"clock"),("C",r"tower"),("S",r"(street(?! signs?)|town)")],
 8: [("O",r"(apples?|produce|fruits?)"),("A",r"(bustling|bustles|crowded|busy)"),("A",r"fresh"),("V",r"(shop|shopping|brows\w+)"),("C",r"stalls?"),("C",r"(people|shoppers?|crowds?|crowded|vendors?)"),("S",r"market"),("S",r"(sunny|sunlight|sunlit)"),("S",r"outdoors?")],
 9: [("O",r"dogs?"),("A",r"(two|both)"),("A",r"yellow"),("A",r"play\w*"),("V",r"(wrestl\w*|tug\w*|tussl\w*|tumbl\w*|romp\w*)"),("C",r"(frisbee|toy)"),("S",r"(snow|snowy|snow-covered|snow-filled)")],
 10: [("O",r"(motor|sail)?boats?"),("A",r"(calm|serene|tranquil)"),("V",r"(dock(ed|ing)|moored)"),("C",r"(trees?|greenery|grassy|foliage)"),("C",r"(hills?|mountains?|hillsides?)"),("S",r"(lakesides?|lake|lakeshore)"),("S",r"(sky|sunny)")],
 11: [("O",r"trains?"),("A",r"rocky"),("A",r"narrow"),("A",r"steep"),("V",r"(travel\w*|navigat\w+|emerg\w+|wind(s|ing)|pass(es|ing))"),("C",r"cliffs?"),("S",r"(mountains?|mountainous|gorge|canyon|pass)")],
 12: [("O",r"horses?"),("A",r"two"),("A",r"white"),("A",r"red"),("C",r"(plumes?|feather(s|ed)?(?! tails?))"),("C",r"harness\w*"),("C",r"carriages?")],
 13: [("O",r"cakes?(?! (stand|server|knife|topper))"),("A",r"(golden-brown|golden)"),("A",r"bundt"),("V",r"(slices|slicing|sliced by|cuts|cutting|to cut|being sliced)"),("C",r"(person|hand|someone)"),("C",r"(glass|platter|stand)")],
 14: [("O",r"horses?(back)?(?!-drawn)"),("V",r"(rides?|riding|horseback)"),("C",r"(man|cowboy|person)"),("C",r"hat"),("C",r"(people|onlookers?|pedestrians|crowd)"),("S",r"(street|town)"),("S",r"(sunny|daytime|outdoors?)")],
 15: [("O",r"(man|person|reenactors?|participants)"),("A",r"(medieval|medieval-style|medieval-themed)"),("V",r"(talk\w*|us(es|ing)|speak\w*)"),("C",r"(phone|cellphone|smartphone)"),("C",r"tents?"),("S",r"(outdoors?|gathering|fair|event|festival)")],
 16: [("O",r"oranges?"),("A",r"blue"),("A",r"(woven|wicker)"),("C",r"lemons?"),("C",r"(citrus|fruits?)"),("S",r"baskets?")],
 17: [("O",r"(player|boys?|youth|child)"),("A",r"(smiling|smiles)"),("A",r"young"),("A",r"red"),("V",r"(pos(es|ing|ed)|holds?|holding)"),("C",r"bats?"),("C",r"uniforms?"),("C",r"baseball"),("A",r"white"),("S",r"(grass|grassy|field)")],
 18: [("O",r"cakes?"),("A",r"(birthday)"),("A",r"(large|decorated)"),("V",r"gather(s|ed)?"),("C",r"(people|guests|family|others)"),("C",r"tables?"),("S",r"(party|celebration|indoors?)")],
 19: [("O",r"scissors"),("A",r"(giant|oversized|large)"),("A",r"(smiling|smiles)"),("A",r"plaid"),("V",r"(holds?|holding)"),("C",r"(man|person)"),("C",r"glasses"),("S",r"(indoors?|indoor|setting|room)")],
}
