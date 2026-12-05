# Alertmanager -> Slack delivery evidence (redacted)

The webhook URL is a private runtime secret (`SLACK_WEBHOOK_URL` in the git-ignored `.env`); it appears nowhere in this repository.
Alertmanager loaded it from `/tmp/slack_url` (81 characters, prefix `https://hooks.slack.com/services/`).

## Procedure (real alert, no manual alert injection)
1. `docker compose stop app` at 06:28:27 UTC. Prometheus rule `NvdaAppDown` (`up{job="nvda-app"} == 0` for 30s, see `monitoring/alert_rules.yml`) evaluated it.
2. 06:29:24 UTC: Alertmanager API `/api/v2/alerts` listed `NvdaAppDown` as `active`; Alertmanager sent the Slack notification.
3. `docker compose start app` at 06:29:49 UTC. 06:30:18 UTC: no active alerts and the Slack notification counter rose to 2 (the `send_resolved: true` message).
4. The app was ready again afterwards with the same serving model (`/ready` -> `nvda-20261205054958-hgb-d3ce8f`), i.e. a restart reloads the persisted model.

## Alertmanager delivery counters after the test (`GET :9093/metrics`)
```
    alertmanager_notifications_failed_total{integration="slack",reason="clientError"} 0
    alertmanager_notifications_failed_total{integration="slack",reason="contextCanceled"} 0
    alertmanager_notifications_failed_total{integration="slack",reason="contextDeadlineExceeded"} 0
    alertmanager_notifications_failed_total{integration="slack",reason="other"} 0
    alertmanager_notifications_failed_total{integration="slack",reason="serverError"} 0
    alertmanager_notifications_total{integration="slack"} 2
```
`alertmanager_notifications_total{integration="slack"} 2` = one firing + one resolved delivery; every `..._failed_total` reason is 0.

Slack-side confirmation (the messages visible in the channel) must be checked by the person who owns the channel.
