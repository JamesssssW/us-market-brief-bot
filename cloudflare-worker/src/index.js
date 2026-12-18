/**
 * Optional Cloudflare Worker precision cron trigger for premarket.yml in us-stock-discord-bot.
 * Required Worker Secret:
 *   wrangler secret put GITHUB_TOKEN (PAT with actions:write scope on JamesssssW/us-stock-discord-bot)
 */

export default {
  async scheduled(event, env, ctx) {
    const url = `https://api.github.com/repos/${env.GITHUB_OWNER}/${env.GITHUB_REPO}/actions/workflows/${env.WORKFLOW_FILE}/dispatches`;
    const resp = await fetch(url, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${env.GITHUB_TOKEN}`,
        Accept: "application/vnd.github+json",
        "User-Agent": "us-stock-discord-bot-cf-worker",
        "X-GitHub-Api-Version": "2022-11-28",
      },
      body: JSON.stringify({
        ref: env.GITHUB_REF || "main",
        inputs: {
          dry_run: false,
          force: false,
          include_sources: false,
        },
      }),
    });

    if (!resp.ok) {
      const text = await resp.text();
      throw new Error(`GitHub dispatch failed (${resp.status}): ${text}`);
    }
    console.log(`Triggered ${env.WORKFLOW_FILE} successfully at ${new Date().toISOString()}`);
  },
};
