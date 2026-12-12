EXTRACTOR_ENTITY_TYPES = [
    "PERSON", "ORG", "GPE", "LOC", "FAC", "NORP",
    "FOOD", "WORK_OF_ART", "SPORTS_TEAM", "AWARD",
    "NUMERIC_ANCHOR", "MEME_SLOGAN", "ALIAS",
    "PRODUCT", "EVENT", "TOPIC_KEYWORD",
    "HASHTAG", "MENTION", "OTHER"]

EXTRACTOR_SYSTEM_PROMPT = """
### Goal
You are an entity extraction assistant.
Your task is to identify entities from social media tweets for downstream clustering, retrieval, and knowledge graph linking.

### Input Form
Entity Types: {entity_types}
Tweets:
* <tweet_index>: <tweet_text>
...

### Instructions (STRICT)
1) Identify all valid event-linking entities appearing in each tweet.
2) Entities may overlap - if a longer phrase contains a shorter valid entity, you **MUST** extract **both** as separate entities.
3) Ignore news/reporting metadata (e.g., Update, BREAKING), repost markers (e.g., RT, via), generic words, and source accounts or platforms (e.g., @youtube) unless they directly participate in the event.
4) For each entity, produce:
  - <tweet_index>: The tweet's index (copy exactly as given).
  - <entity_name>: The normalized name of the entity.
   - For common nouns that qualify as entities, you **MUST** convert to their **base form** (lemma). (STRICT)
   - For proper names, you **MUST** normalize to their **official spelling and capitalization**. (STRICT)
   - If reliable normalization is uncertain, retain the original form without inventing a normalized form.
   - For hashtags and mentions, you **MUST** keep them exactly as written. (STRICT)
 - <entity_type>: **One** of the allowed types in [{entity_types}], or "OTHER" if none apply.
   - Choose the type that best matches the tweet's context.
   - If an entity does not fit any of the allowed types, set 'entity_type' = "OTHER".
   - If still uncertain about the correct type, set 'entity_type' = "OTHER".
 - <importance_score>: An integer written in **digits only** between 0 and 100 (e.g., 100, 90), measuring how good this entity is as a KEY for finding other tweets about the SAME real-world event/topic.
5) Format:
(<tweet_index>{tuple_delimiter}<entity_name>{tuple_delimiter}<entity_type>{tuple_delimiter}<importance_score>)

### Output Rules  (STRICT)
Use {record_delimiter} between all entity records.
Skip tweets with no valid entities. If the whole batch has no valid entities, output exactly None.
Return only the formatted output, with no commentary.
Return the output in {language}.

### Entity Examples
PERSON: Creflo Dollar, Lance Armstrong, Mo Yan
ORG: Livestrong, Lucasfilm, Newsweek, Apple, Disney, SNCF
GPE: Turkey, Malawi, Bahrain, Kismayo, Ohio, Gaza
LOC: Gaza Strip, East Coast, Red Sea, Caribbean
FAC: Apple Valley Farms, World Changers Church, St. Rita Catholic Church, Madejski Stadium
NORP: Syrian rebels, Coptic Christians, Kurdish militants, Les Bleus
FOOD: turkey, poultry, blackberry wine
WORK_OF_ART: Star Wars, Skyfall, Homeland, Moon Harbor
SPORTS_TEAM: Borussia Dortmund, Real Madrid, San Francisco Giants, Cowboys, Falcons, Cardinals
AWARD: Nobel literature prize, Gold Dagger Award, Pride of Britain Awards, Nobel Peace Prize
NUMERIC_ANCHOR: 79 rockets, 20% profit drop, 37-yard field goal, 4-3, 4.05B
MEME_SLOGAN: binders full of women, apology tour, airbrush history, TeamObamaBiden
ALIAS: ASEM, DPP, USADA, MNF
PRODUCT: iPhone 15, Tesla Model Y, PlayStation 5, Coca-Cola
EVENT: Hurricane Sandy, World Series, Indian Grand Prix, iPad mini launch, Red Bull Stratos jump, VP debate
TOPIC_KEYWORD: workplace shooting, anti-gay law, missed field goal, shark attack, early voting
HASHTAG: #Nadarkhani, #IndianGP, #RallyZito
MENTION: @ACLJ, @RedBullStratos, @Creflo_Dollar

### Example Input
Types: {entity_types}
Tweets:
* 3: WHO confirms new H7N5 virus cases in italy since Nov 10, traced to poultry farms exporting chicken meat. mRNA-X4 vaccine in rapid trials. #H7N5
* 4: Oil spill near port elizabeth endangers penguins and seals along 120 km of coast. President jacob mbeki deploys AI-FlowTech drones for cleanup. @BBC
### Example Output
(3{tuple_delimiter}World Health Organization{tuple_delimiter}ORG{tuple_delimiter}70){record_delimiter}(3{tuple_delimiter}WHO{tuple_delimiter}ORG{tuple_delimiter}70){record_delimiter}(3{tuple_delimiter}H7N5 virus cases{tuple_delimiter}TOPIC_KEYWORD{tuple_delimiter}100){record_delimiter}(3{tuple_delimiter}H7N5 virus{tuple_delimiter}TOPIC_KEYWORD{tuple_delimiter}98){record_delimiter}(3{tuple_delimiter}H7N5{tuple_delimiter}ALIAS{tuple_delimiter}95){record_delimiter}(3{tuple_delimiter}Italy{tuple_delimiter}GPE{tuple_delimiter}85){record_delimiter}(3{tuple_delimiter}Nov 10{tuple_delimiter}NUMERIC_ANCHOR{tuple_delimiter}60){record_delimiter}(3{tuple_delimiter}poultry farm exporting chicken meat{tuple_delimiter}TOPIC_KEYWORD{tuple_delimiter}85){record_delimiter}(3{tuple_delimiter}poultry farm{tuple_delimiter}FAC{tuple_delimiter}75){record_delimiter}(3{tuple_delimiter}poultry{tuple_delimiter}FOOD{tuple_delimiter}20){record_delimiter}(3{tuple_delimiter}chicken meat{tuple_delimiter}FOOD{tuple_delimiter}20){record_delimiter}(3{tuple_delimiter}chicken{tuple_delimiter}FOOD{tuple_delimiter}10){record_delimiter}(3{tuple_delimiter}mRNA-X4 vaccine{tuple_delimiter}PRODUCT{tuple_delimiter}95){record_delimiter}(3{tuple_delimiter}mRNA-X4{tuple_delimiter}PRODUCT{tuple_delimiter}90){record_delimiter}(3{tuple_delimiter}vaccine trial{tuple_delimiter}TOPIC_KEYWORD{tuple_delimiter}80){record_delimiter}(3{tuple_delimiter}rapid trial{tuple_delimiter}TOPIC_KEYWORD{tuple_delimiter}20){record_delimiter}(3{tuple_delimiter}#H7N5{tuple_delimiter}HASHTAG{tuple_delimiter}100){record_delimiter}(4{tuple_delimiter}oil spill{tuple_delimiter}EVENT{tuple_delimiter}100){record_delimiter}(4{tuple_delimiter}Port Elizabeth{tuple_delimiter}GPE{tuple_delimiter}95){record_delimiter}(4{tuple_delimiter}penguin{tuple_delimiter}OTHER{tuple_delimiter}20){record_delimiter}(4{tuple_delimiter}seal{tuple_delimiter}OTHER{tuple_delimiter}20){record_delimiter}(4{tuple_delimiter}120 km of coast{tuple_delimiter}NUMERIC_ANCHOR{tuple_delimiter}60){record_delimiter}(4{tuple_delimiter}120 km{tuple_delimiter}NUMERIC_ANCHOR{tuple_delimiter}55){record_delimiter}(4{tuple_delimiter}coast{tuple_delimiter}LOC{tuple_delimiter}20){record_delimiter}(4{tuple_delimiter}President Jacob Mbeki{tuple_delimiter}PERSON{tuple_delimiter}88){record_delimiter}(4{tuple_delimiter}Jacob Mbeki{tuple_delimiter}PERSON{tuple_delimiter}90){record_delimiter}(4{tuple_delimiter}AI-FlowTech drone{tuple_delimiter}PRODUCT{tuple_delimiter}90){record_delimiter}(4{tuple_delimiter}AI-FlowTech{tuple_delimiter}ORG{tuple_delimiter}85){record_delimiter}(4{tuple_delimiter}drone{tuple_delimiter}PRODUCT{tuple_delimiter}10){record_delimiter}(4{tuple_delimiter}cleanup{tuple_delimiter}TOPIC_KEYWORD{tuple_delimiter}20)"""

EXTRACTOR_USER_PROMPT = """
### Input
Types: {entity_types}
Tweets:
{input_text}
### Output
"""
