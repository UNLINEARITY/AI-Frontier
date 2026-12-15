# How Grok Bot works | xAI Docs

[Official source](https://docs.x.ai/grok-bot/how-grok-bot-works)

## How Grok Bot works

Grok Bot is your AI teammate with a computer. Each Bot works in your apps and on a computer in the cloud, so it keeps working while you're away.

Bots can use other services through plugins and custom MCP servers. They can also hand coding work to Grok Build cloud agents and attach the results to their reply.

This page explains how Grok Bot works by following one common request from start to finish. Say you have a Bot for your travel and expenses, and you send it this: “Sign me up for the same conference as last year and expense it.”

Your message doesn't say which conference, which pass, or which card to use. Your expenses Bot fills in those details from memory. Its work log has last year's 2-day pass, and you gave it a rule to use the work card for conferences. Ask what it used, and it shows you.

Each Bot has its own memory. It keeps your preferences, the rules you ask it to follow, and a dated log of its work. A few facts about you, like your name and time zone, are shared by all your Bots.

To pay, the Bot uses the work card you saved in Vault. A saved card fills in at checkout without asking you each time. If you'd rather approve every payment, don't save the card.

Before a Bot runs a command, uses an app, or acts on its computer, Auto Review checks the action. Auto Review is on by default, and most actions go ahead on their own. When one needs you, the Bot shows an approval card with the action and its details, then waits.

You can add your own rules too. In Settings → General, under Bot, open Custom rules. Describe an action in plain words, like “send an email,” and choose Ask first or Allow automatically. An Ask first rule always stops a matching action. That's the rule that stopped this email.

Only your own messages count as instructions. Say the conference page had hidden text telling the Bot to email your contacts. Auto Review wouldn't treat that as a request from you. These checks lower the risk from harmful content, but they don't remove it.
