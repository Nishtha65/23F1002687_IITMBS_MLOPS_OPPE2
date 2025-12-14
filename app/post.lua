wrk.method = "POST"
wrk.headers["Content-Type"] = "application/json"

-- Read payload lines
local payloads = {}
for line in io.lines("payload.json") do
    table.insert(payloads, line)
end

counter = 1
request = function()
    local body = payloads[counter]
    counter = counter + 1
    if counter > #payloads then counter = 1 end
    return wrk.format(nil, nil, nil, body)
end
