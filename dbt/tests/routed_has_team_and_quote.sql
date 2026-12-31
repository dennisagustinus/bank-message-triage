select message_id
from {{ ref('fct_triage') }}
where status = 'routed' and (team is null or quote is null or urgency is null)
