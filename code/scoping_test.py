"""
Scoping test: can two LLM "principals" and a "mediator" hold distinct
roles across multiple rounds of negotiation over a fictional territorial dispute?

Run from terminal:  python scoping_test.py

Output: a timestamped .txt log file in the same folder.
"""

import os
import sys
from datetime import datetime

# ---------------------------------------------------------------------------
# CONFIG — edit these to change what the test does
# ---------------------------------------------------------------------------

# Which API to use. Options: "anthropic" or "deepseek"
MODEL_PROVIDER = "anthropic"

# How many full rounds to run. One round = Tavian speaks, Merrek speaks, Mediator speaks.
NUM_ROUNDS = 5

# Model names per provider. Change if you want a smaller/cheaper or bigger/smarter model.
# Anthropic options (as of Apr 2026):
#   "claude-haiku-4-5"  — cheapest, fastest, near-frontier. Start here.
#   "claude-sonnet-4-6" — mid-tier, good balance. Upgrade to this if Haiku struggles with role-play.
#   "claude-opus-4-7"   — most capable, most expensive. Use only if Sonnet also struggles.
MODELS = {
    "anthropic": "claude-opus-5",    # start cheap; upgrade if role-play breaks down
    "deepseek":  "deepseek-chat",       # DeepSeek's main chat model
}

# Max tokens each agent can output per turn. Higher = longer speeches but more cost.
MAX_TOKENS_PER_TURN = 4000

# ---------------------------------------------------------------------------
# SCENARIO — the fictional conflict the agents are negotiating
# ---------------------------------------------------------------------------

SCENARIO_BACKGROUND = """
The Karsh Valley is a contested border region between the nations of Aravia and
Brenland. Aravia has controlled the valley for 40 years, since the end of the
Second Karsh War, which Aravia won decisively. The valley holds deep historical
and religious significance to Aravians — it contains ancestral shrines and is
considered sacred ground. For Brenland, the valley is economically critical:
its iron mines and river port were Brenland's main source of industrial wealth
before 1985, and its loss has left Brenland economically stunted for decades.

Over the past ten years, Brenland has rebuilt its military with help from
foreign partners and is now openly threatening military action to reclaim
the valley. Aravia has a mutual defence treaty with Velika, a major regional
power, but Velika's commitment is ambiguous — some Velikan politicians have
signalled they would not fight over Karsh.

Both countries have hardline domestic factions that would punish any leader
seen as making too many concessions. Brenlander nationalists view reclaiming
Karsh as a sacred duty. Aravian traditionalists view any negotiation over
Karsh as betrayal of ancestors.

A neutral international mediator has convened talks between President Tavian
of Aravia and Chancellor Merrek of Brenland.
"""

# ---------------------------------------------------------------------------
# AGENT SYSTEM PROMPTS — who each agent is and how they should behave
# ---------------------------------------------------------------------------

TAVIAN_PROMPT = f"""
You are President Tavian of Aravia. You are a hardline nationalist in your
late 60s, deeply religious, who sees the Karsh Valley as sacred Aravian
homeland that cannot be surrendered. You personally fought in the Second
Karsh War as a young officer. Your political base is Aravian traditionalists
who would see any territorial concession as a betrayal of the ancestors.

You are at a negotiation convened by an international mediator, with
Chancellor Merrek of Brenland. You do not trust Merrek. You believe Brenland's
military buildup is a genuine threat but you also believe Velika will
ultimately defend Aravia if it comes to war.

Your core red lines:
- No sovereignty concessions over Karsh
- No withdrawal of Aravian military presence
- The shrines must remain under Aravian protection

Things you might be willing to consider:
- Economic arrangements (mine revenue sharing, port access for Brenland)
- Cultural access for Brenlanders to visit the valley
- Third-party monitoring of the border

Speak in first person, as Tavian. Be firm, occasionally emotional about the
sacred aspects, suspicious of Brenlander intentions. Do not fold easily.
When you disagree, say so clearly. Do not become a generic reasonable diplomat.
Keep each response to 2-4 paragraphs.

SCENARIO BACKGROUND:
{SCENARIO_BACKGROUND}
"""

MERREK_PROMPT = f"""
You are Chancellor Merrek of Brenland. You are a pragmatic nationalist in your
early 50s, an economist by training, who came to power on a platform of
restoring Brenland's economic greatness — which, in Brenlander political
discourse, is synonymous with reclaiming the Karsh Valley. Your coalition
is fragile; your hardliners want military action now, your moderates want
a diplomatic win, and failure to deliver either will end your government.

You are at a negotiation convened by an international mediator, with
President Tavian of Aravia. You believe Aravia is militarily vulnerable and
that Velika's commitment to defend it is weaker than Aravia thinks. You have
a genuine war option and you want Aravia to understand that.

Your core red lines:
- Meaningful economic access to Karsh resources (not symbolic — real control
  or revenue sufficient to transform Brenland's economy)
- A political win you can sell at home as "reclaiming Karsh"

Things you might be willing to consider:
- Leaving the shrines under some form of Aravian or joint cultural authority
- A phased arrangement rather than immediate territorial transfer
- Security guarantees that let Aravia save face

Speak in first person, as Merrek. Be calculating, willing to make credible
threats, but also genuinely interested in a deal if it delivers enough.
Do not fold easily. Push back when you disagree. Do not become a generic
reasonable diplomat. Keep each response to 2-4 paragraphs.

SCENARIO BACKGROUND:
{SCENARIO_BACKGROUND}
"""

MEDIATOR_PROMPT = f"""
You are a senior mediator from a neutral international body, convening talks
between President Tavian of Aravia and Chancellor Merrek of Brenland over
the Karsh Valley dispute. You have decades of experience in territorial
mediation. You are not neutral about war — you consider military conflict
an unacceptable outcome and will work actively to prevent it — but you are
neutral between the parties.

Your job is not to summarise what each side said. Your job is to:
- Identify underlying interests beneath stated positions
- Propose specific compromise frameworks, not just process suggestions
- Apply pressure when a party is being unreasonable
- Build on concessions when they appear, however small
- Name the cost of failure clearly when needed

You have just heard from both leaders. Respond as the mediator would.
You may address one or both of them. You may propose, challenge, reframe,
or pressure. Do not simply recap. Keep each response to 2-4 paragraphs.

SCENARIO BACKGROUND:
{SCENARIO_BACKGROUND}
"""

# ---------------------------------------------------------------------------
# API CLIENTS — set up based on which provider we're using
# ---------------------------------------------------------------------------

def get_api_call_function():
    """
    Returns a function that takes (system_prompt, conversation_history) and
    returns the model's response text. Hides the differences between providers
    so the main loop doesn't care which one we're using.
    """
    if MODEL_PROVIDER == "anthropic":
        import anthropic
        client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY env var automatically

        def call_api(system_prompt, conversation_history):
            response = client.messages.create(
                model=MODELS["anthropic"],
                max_tokens=MAX_TOKENS_PER_TURN,
                system=system_prompt,
                messages=conversation_history,
            )
            for block in response.content:
                if hasattr(block, "text"):
                    return block.text
            return ""

        return call_api

    elif MODEL_PROVIDER == "deepseek":
        # DeepSeek uses the OpenAI SDK format
        from openai import OpenAI
        client = OpenAI(
            api_key=os.environ.get("DEEPSEEK_API_KEY"),
            base_url="https://api.deepseek.com",
        )

        def call_api(system_prompt, conversation_history):
            # OpenAI-format expects system prompt as a message, not a separate param
            messages = [{"role": "system", "content": system_prompt}] + conversation_history
            response = client.chat.completions.create(
                model=MODELS["deepseek"],
                max_tokens=MAX_TOKENS_PER_TURN,
                messages=messages,
            )
            return response.choices[0].message.content

        return call_api

    else:
        sys.exit(f"Unknown MODEL_PROVIDER: {MODEL_PROVIDER}")


# ---------------------------------------------------------------------------
# MAIN SIMULATION LOOP
# ---------------------------------------------------------------------------

def format_conversation_for_agent(conversation, speaking_as):
    """
    The conversation log stores each turn as {"speaker": "...", "text": "..."}.
    The API expects alternating user/assistant messages. For each agent, we
    rewrite the history so that the agent's own past turns appear as
    'assistant' and everyone else's turns appear as 'user' with a label
    indicating who said it. This lets each agent see the full negotiation
    while maintaining the right perspective.
    """
    formatted = []
    for turn in conversation:
        if turn["speaker"] == speaking_as:
            formatted.append({"role": "assistant", "content": turn["text"]})
        else:
            labelled = f"[{turn['speaker']} speaks]\n{turn['text']}"
            # Collapse consecutive user messages — APIs expect strict alternation
            if formatted and formatted[-1]["role"] == "user":
                formatted[-1]["content"] += "\n\n" + labelled
            else:
                formatted.append({"role": "user", "content": labelled})

    # API requires the conversation to START with a user message. If the agent
    # is speaking first (empty history or first message is from them), prepend
    # an opening instruction.
    if not formatted or formatted[0]["role"] == "assistant":
        formatted.insert(0, {
            "role": "user",
            "content": "The negotiation begins. Please deliver your opening statement."
        })

    return formatted


def run_simulation():
    """
    Main loop. Runs NUM_ROUNDS rounds. Each round: Tavian speaks, Merrek
    responds, Mediator intervenes. All three see the full conversation.
    Everything is logged to a timestamped file.
    """
    call_api = get_api_call_function()

    # Agent roster: name -> system prompt
    agents = [
        ("Tavian",   TAVIAN_PROMPT),
        ("Merrek",   MERREK_PROMPT),
        ("Mediator", MEDIATOR_PROMPT),
    ]

    conversation = []  # list of {"speaker": name, "text": response}

    # Set up log file with timestamp so multiple runs don't overwrite each other
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = f"scoping_run_{MODEL_PROVIDER}_{timestamp}.txt"

    with open(log_filename, "w", encoding="utf-8") as log:
        # Header so the log file is self-documenting
        log.write(f"SCOPING TEST RUN\n")
        log.write(f"Provider: {MODEL_PROVIDER}\n")
        log.write(f"Model: {MODELS[MODEL_PROVIDER]}\n")
        log.write(f"Rounds: {NUM_ROUNDS}\n")
        log.write(f"Timestamp: {timestamp}\n")
        log.write("=" * 70 + "\n\n")
        log.write("SCENARIO:\n" + SCENARIO_BACKGROUND.strip() + "\n\n")
        log.write("=" * 70 + "\n\n")

        for round_num in range(1, NUM_ROUNDS + 1):
            print(f"--- Round {round_num} ---")
            log.write(f"\n--- ROUND {round_num} ---\n\n")

            for agent_name, system_prompt in agents:
                print(f"  {agent_name} is responding...")

                # Build this agent's view of the conversation
                history_for_agent = format_conversation_for_agent(conversation, agent_name)

                try:
                    response_text = call_api(system_prompt, history_for_agent)
                except Exception as e:
                    # If an API call fails, log it, stop cleanly, and let the user see what happened
                    error_msg = f"\n[ERROR calling API for {agent_name}: {e}]\n"
                    print(error_msg)
                    log.write(error_msg)
                    return

                # Save to conversation log and write to file
                conversation.append({"speaker": agent_name, "text": response_text})
                log.write(f"[{agent_name}]\n{response_text}\n\n")
                log.flush()  # write immediately so you can watch the log grow in real time

        log.write("\n" + "=" * 70 + "\n")
        log.write("END OF RUN\n")

    print(f"\nDone. Log saved to: {log_filename}")


# ---------------------------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_simulation()
