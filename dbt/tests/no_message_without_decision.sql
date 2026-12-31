select m.message_id
from {{ ref('stg_messages') }} as m
left join {{ ref('stg_decisions') }} as d on m.message_id = d.message_id
where d.message_id is null
