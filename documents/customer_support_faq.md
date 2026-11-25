# NovaDesk — Customer Support FAQ

_This article covers NovaDesk Helpdesk, Flow, Insights, and Inbox. It is written for customer administrators and support agents._

## 1. Product Information

NovaDesk is a customer support and productivity platform with four products on one account:

- **Helpdesk** — shared inbox and ticketing, with assignment, canned replies, SLA timers, and a self-service help centre.
- **Flow** — a visual workflow builder that automates repetitive support work using triggers, conditions, and actions.
- **Insights** — dashboards and scheduled reports on response time, resolution time, backlog, workload, CSAT, and SLA compliance. Data refreshes every 15 minutes.
- **Inbox** — a lightweight shared mailbox for teams not ready for full ticketing; items can be converted into Helpdesk tickets in one click.

**Plans:**

| Plan | Price | Active Flow workflows | Insights history | Uptime SLA |
| --- | --- | --- | --- | --- |
| Starter | $19 per agent / month | 10 | 13 months | None |
| Growth | $39 per agent / month | 50 | 13 months | 99.9% |
| Enterprise | Custom | Unlimited | 36 months | 99.95% |

Prices are shown for annual billing; monthly billing costs two months more per year. Every plan includes unlimited customer records and a 14-day free trial. An agent seat is any user who can reply to customers; read-only viewers are free on Growth and Enterprise.

## 2. How to Create a Support Ticket

You can create a ticket in five ways:

1. **Help centre portal** — go to help.novadesk.example and click **Submit a request**.
2. **Email** — send a message to support@novadesk.example. The subject line becomes the ticket subject and attachments are carried over.
3. **In-app widget** — click the help bubble in the bottom-right corner of the NovaDesk app.
4. **Chat** — start a conversation with the support bot and choose **Talk to a human**; the transcript is attached to the ticket.
5. **API** — `POST https://api.novadesk.example/v2/tickets` with a JSON body containing `subject`, `description`, `requester_email`, and optionally `priority` and `attachments`.

Every ticket receives an ID in the format **ND-#####** (for example, ND-48213). Please include the ticket ID in any follow-up email so it is added to the existing conversation instead of creating a duplicate.

**Required information for faster help:** the affected product (Helpdesk, Flow, Insights, or Inbox), the exact steps that led to the problem, what you expected to happen, what actually happened, the approximate time of the issue including your time zone, and any error message or screenshot.

## 3. Ticket Tracking

- **Portal:** sign in at help.novadesk.example and open **My requests**. All tickets where you are the requester appear here with their current status and full history.
- **Email:** every update includes the ticket ID and a direct link. Reply to the email to add a comment; do not change the subject line, or a new ticket may be created.
- **In-app:** the widget shows your open tickets and unread replies.
- **Notifications:** email notifications are on by default. Administrators can add Slack or Microsoft Teams notifications per queue under **Settings → Notifications**.
- **Shared visibility:** if you are an agent, the ticket appears in the queue selected by your team's routing rules, not in "My requests".

## 4. Ticket Statuses

| Status | Meaning |
| --- | --- |
| **New** | Created but not yet opened by an agent |
| **Open** | An agent has picked it up and is working on it |
| **Pending Customer** | Waiting for information or confirmation from you; the SLA timer pauses |
| **Suspended** | Parked on a linked bug or a third-party dependency; a reason is always recorded |
| **Resolved** | A solution has been provided; the ticket reopens automatically if you reply |
| **Closed** | Final state. Resolved tickets close automatically after **7 days** if there is no reply |

Only an agent can change a status. You can reopen a Resolved ticket by replying within the 7-day window; after it is Closed, open a new ticket and reference the old ID.

**Priorities** set the response target: **P1 Critical** (platform unavailable or data loss), **P2 High** (major feature unusable, no workaround), **P3 Normal** (default), **P4 Low** (question, cosmetic issue, or feature request). Priority can be changed by support if it does not match the impact you describe.

## 5. Login Troubleshooting

If you cannot sign in:

1. Check that you are using the correct email address and that your organisation's single sign-on is selected (Google, Microsoft, or Okta). Using a password on an SSO-enabled account will fail.
2. Clear cookies for `*.novadesk.example` or try a private/incognito window. Third-party cookie blocking in some browsers interrupts the SSO redirect.
3. Make sure the system clock on your device is accurate — an incorrect clock invalidates security tokens.
4. If your organisation enforces SSO, the "Forgot password" link is intentionally hidden; contact your NovaDesk administrator.
5. **Lockout:** after **5 failed attempts**, the account locks for **15 minutes**. The lock clears automatically; there is no unlock link.
6. Check status.novadesk.example for an active incident before assuming a local problem.

Administrators can review sign-in events under **Settings → Security → Sign-in activity** for the last 30 days.

## 6. Password Reset

- Click **Forgot password?** on the sign-in page and enter your email address.
- The reset link is valid for **60 minutes**, can be used **once**, and is sent from no-reply@novadesk.example. Check spam and the "Promotions" tab if it does not arrive within 10 minutes.
- Passwords must be at least **12 characters**. NovaDesk checks new passwords against known breached lists and rejects them.
- Passwords expire every **180 days** for accounts without two-factor authentication; accounts with 2FA enabled never expire.
- Two-factor authentication is optional for agents and **mandatory for administrators**.
- If you no longer have access to your email address, an administrator in your organisation must update it under **Settings → Users**. NovaDesk support cannot change account email addresses without written confirmation from an organisation owner.
- Support agents will never ask you for your password. Treat any such request as phishing and report it to security@novadesk.example.

## 7. File Attachments

- Maximum size: **25 MB per file**.
- Maximum **10 files per message**, and **100 MB total per ticket**.
- Supported types: PDF, PNG, JPG, GIF, CSV, TXT, DOCX, XLSX, PPTX, and ZIP.
- Unsupported types are rejected with the error `415 Unsupported file type`. Renaming a file does not bypass the check.
- Attachments are scanned for malware. A file that fails the scan is removed and the message is flagged for the agent.
- Attachments are stored in the region selected for your account and are deleted **90 days** after the ticket is closed.
- **Screenshot tip:** include the full browser window, including the URL bar, and the timestamp if visible. This resolves a large share of issues on the first reply.

## 8. Common Troubleshooting

**Emails from customers are not creating tickets.** Check that the address is still verified under **Settings → Channels → Email**. A domain change requires a new DNS record, which can take up to 24 hours to propagate. Also check the spam folder of the connected mailbox.

**Customers are not receiving replies.** Ask them to check spam and to add support@novadesk.example to their allowlist. Verify the "From" address in **Settings → Channels → Email Outbound**. Sending domains must pass SPF, DKIM, and DMARC; the setup wizard shows each check.

**Widget does not appear on my website.** Confirm the snippet is placed before the closing `</body>` tag, that no content security policy blocks `cdn.novadesk.example`, and that the widget is enabled for the correct environment.

**Reports show different numbers than the queue.** Insights counts a ticket in the period when it was **created**, while queue views count it by **current status**. Apply the same date filter and metric definition to both.

**Flow workflow is not triggering.** Check that the workflow is **Active**, that the trigger filters match (for example, the ticket priority), and review the run log under **Flow → Runs** for the last execution and its error.

**Page is slow or shows stale data.** Refresh with Ctrl/Cmd+Shift+R. Insights data can be up to 15 minutes old by design; Helpdesk screens update instantly.

**Data appears in the wrong region.** Region is fixed at account creation. Migrating between US-East, EU-West, and AP-Southeast requires a project with the Customer Success team and a scheduled maintenance window.

## 9. NovaDesk Flow Workflows

Flow automates repetitive work without code. Every workflow has three parts:

- **Trigger** — what starts it: ticket created, ticket updated, status changed, SLA breached, scheduled time, inbound webhook, or a new Inbox item.
- **Conditions** — optional filters, for example "priority is P2 and the customer's plan is Growth".
- **Actions** — what happens: assign to a team or agent, add a tag, set a field, send a canned reply, notify a Slack channel, or call a webhook.

Details that matter in practice:

- **Limits:** 10 active workflows on Starter, 50 on Growth, unlimited on Enterprise. Inactive (draft) workflows do not count toward the limit.
- **Timing:** schedule-based workflows run at most once every **60 seconds**; event-based workflows (ticket created, webhook) run within a few seconds.
- **Loop protection:** a workflow cannot trigger itself. An action that updates a ticket will not re-run the same workflow, but it can trigger a different one.
- **Testing:** use **Test run** with a sample ticket before activating. Test runs do not send customer-visible replies.
- **Templates:** the library includes starter templates for triage, SLA escalation, VIP routing, and CSAT follow-up.
- **Errors:** a failed action retries **3 times** with exponential backoff, then the run is marked Failed and the workflow owner is emailed. Runs are retained for **30 days**.

## 10. NovaDesk Insights Analytics

- **Dashboards:** first-response time, resolution time, backlog age, tickets by channel, agent workload, CSAT, and SLA compliance. Each dashboard can be filtered by queue, team, tag, and date range.
- **Custom reports:** build a report from any metric and dimension, then save it to a shared folder or schedule it.
- **Refresh:** data refreshes every **15 minutes**. The timestamp in the top-right corner shows the last successful refresh.
- **History:** 13 months on Starter and Growth, 36 months on Enterprise. Data older than the retention window is permanently deleted and cannot be restored.
- **Exports:** CSV and PDF for any dashboard or report. Scheduled reports can be emailed weekly or monthly to any address in your organisation.
- **Metric definitions:** first-response time is measured from ticket creation to the first public agent reply (internal notes do not count). Resolution time stops when the status becomes Resolved. CSAT is collected on a 1–5 scale from the survey sent when the ticket is resolved, and tickets without a response are excluded from the average.
- **Permissions:** viewers can see dashboards but not build reports; analysts can build; administrators control all sharing settings.

## 11. Customer Support Hours

- **Monday to Friday:** 07:00–21:00 Eastern Time (ET)
- **Saturday and Sunday:** 09:00–17:00 ET — chat and email only, no phone support
- **Public holidays:** reduced rota covering all queues; Growth and Enterprise customers are always answered by a human
- **Engineering on-call:** 24/7 for P1 incidents, every day of the year

ET is UTC−5 in winter and UTC−4 during daylight saving time. Tickets received outside support hours are queued and answered in the order received when support reopens. P1 tickets raised outside hours always page the on-call engineer.

## 12. Contact Details

- **Support email:** support@novadesk.example
- **Help centre and ticket portal:** help.novadesk.example
- **Support phone:** +1 (416) 555-0184 (Monday to Friday, 07:00–21:00 ET)
- **Sales:** sales@novadesk.example
- **Security and privacy:** security@novadesk.example
- **Status page:** status.novadesk.example
- **Headquarters:** 420 Harbour Line, Suite 1200, Toronto, Ontario M5J 2T6, Canada
- **European office:** Rua da Prata 84, 3rd Floor, 1100-052 Lisbon, Portugal

## 13. Response Time Expectations

First-response targets during support hours, by plan and priority:

| Priority | Starter | Growth | Enterprise |
| --- | --- | --- | --- |
| P1 Critical | 1 hour | 1 hour | **30 minutes** |
| P2 High | 8 business hours | 4 business hours | **2 business hours** |
| P3 Normal | 1 business day | 1 business day | **4 business hours** |
| P4 Low | 3 business days | 2 business days | **1 business day** |

- "Business hours" means the support hours above, so a P3 ticket raised at 18:00 ET on Friday is answered by end of day Monday.
- SLA timers pause while a ticket is **Pending Customer** and while it is **Suspended**.
- Response targets cover the first reply, not the final fix. Complex issues receive a workaround or an update at least every **2 business days**.
- Breaching an SLA does not change the priority automatically; support reviews breaches weekly and contacts affected accounts.

## 14. Frequently Asked Questions

**Do I need a credit card for the free trial?** No. The trial runs for 14 days and ends without charge; you choose a plan to continue.

**Can I change plans later?** Yes. Upgrades apply immediately and are pro-rated. Downgrades take effect at the end of the current billing period, and workflows above the new limit are paused, not deleted.

**How are agent seats counted?** One seat per user who can reply to customers. Read-only viewers are free. Seats are billed for the whole month in which they are added.

**Can I import from another helpdesk?** Yes. CSV import is available on every plan, and native importers for Zendesk, Freshdesk, and Intercom are available on Growth and Enterprise. Imports run in the background and email a summary when finished.

**Which languages does the interface support?** English, French, Portuguese, Spanish, and German. Customer-facing text and canned replies can be in any language.

**Can I customise the help centre domain?** Yes, on Growth and Enterprise. Add a CNAME record and verify it under **Settings → Help centre → Domain**. Certificates are issued automatically and usually activate within 60 minutes.

**Where is my data stored?** US-East (Virginia), EU-West (Frankfurt), or AP-Southeast (Singapore), selected at sign-up. Data cannot be moved without a migration project.

**Is NovaDesk secure?** NovaDesk is SOC 2 Type II certified and GDPR compliant. Data is encrypted with TLS 1.2+ in transit and AES-256 at rest. A full security package is available from security@novadesk.example under NDA.

**What is the uptime guarantee?** 99.9% monthly uptime on Growth and 99.95% on Enterprise. Service credits are 10% of the monthly fee for each 0.1% below target, capped at 30% of the monthly fee.

**How do I delete my data?** An organisation owner can request deletion under **Settings → Data → Delete workspace**. Deletion is permanent, completes within 30 days, and removes tickets, attachments, and Insights history.

**Does the API have rate limits?** 120 requests per minute per API token on Growth, 600 on Enterprise. Responses include `X-RateLimit-Remaining`; exceeding the limit returns HTTP 429 with a `Retry-After` header.

**Can I get a demo or training session?** Yes. Growth customers receive one 60-minute onboarding session; Enterprise customers receive a tailored training programme and a dedicated success manager. Book through sales@novadesk.example.
