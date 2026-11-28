from part1.gemma import get_client, call_local_api


def test_call_local_api():
    model = "gemma3:12b"
    base_url = "http://localhost:11434/v1"
    api_key = "ollama"
    query = "Say hello"

    client = get_client(base_url=base_url, api_key=api_key)
    response = call_local_api(client, query, model)
    assert response.choices[0].message.content is not None
    print(response.choices[0].message.content)
