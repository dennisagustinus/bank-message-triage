-- What each team has to pick up, most urgent first.
select
    team,
    urgency,
    count(*) as messages,
    min(sent_at) as oldest
from {{ ref('fct_triage') }}
where status = 'routed'
group by team, urgency
