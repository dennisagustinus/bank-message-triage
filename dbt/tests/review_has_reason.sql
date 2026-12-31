select message_id
from {{ ref('fct_triage') }}
where status = 'review' and coalesce(review_reasons, '') = ''
