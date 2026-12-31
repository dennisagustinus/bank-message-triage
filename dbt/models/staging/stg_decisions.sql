-- The raw table is append only. A message that was replayed keeps its latest successful decision.
select *
from {{ source('raw', 'raw_decisions') }}
where true
qualify row_number() over (
    partition by message_id
    order by case when status = 'failed' then 1 else 0 end, processed_at desc
) = 1
