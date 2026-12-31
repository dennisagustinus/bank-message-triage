select message_id, sent_at, text
from {{ source('raw', 'raw_messages') }}
where true
qualify row_number() over (partition by message_id order by sent_at) = 1
