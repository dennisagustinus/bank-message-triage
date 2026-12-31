select
    m.message_id,
    m.sent_at,
    m.text,
    d.status,
    d.intent,
    d.team,
    d.urgency,
    d.summary,
    d.quote,
    d.review_reasons,
    d.error,
    d.model,
    d.attempts,
    d.latency_ms,
    d.processed_at,
    (d.input_tokens * {{ var('price_in') }} + d.output_tokens * {{ var('price_out') }}) / 1000000.0
        as cost_usd
from {{ ref('stg_messages') }} as m
inner join {{ ref('stg_decisions') }} as d on m.message_id = d.message_id
