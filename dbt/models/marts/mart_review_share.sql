-- Which intents people still have to check by hand, and how often.
select
    intent,
    team,
    count(*) as messages,
    sum(case when status = 'review' then 1 else 0 end) as in_review,
    avg(case when status = 'review' then 1.0 else 0.0 end) as review_share
from {{ ref('fct_triage') }}
where intent is not null
group by intent, team
