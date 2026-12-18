import os

from iantirta.karaoke import ClientKaraokeWorker, KaraokeTask


def main():
    api = ClientKaraokeWorker(
        endpoint="http://localhost:8069",
        access_token=os.environ['IANTIRTA_WORKER_API_TOKEN'],
        # worker_id=9,
        storage_options={
            'provider': 'hf_dataset',
            'access_token': None,
            'repo_id': None,
        }
    )
    demo_data = [
        {
            "source_url": f"test_{i}",
            "karaoke_type": "basic"
        }
        for i in range(1000, 31000)
    ]
    res = api.make_json_request(
        'POST',
        '/json/2/karaoke.karaoke/create',
        {'vals_list': demo_data},
    )
    print(res)

if __name__ == "__main__":
    import logging

    from iantirta.telemetry import netsvc
    netsvc.setup_logger(__name__, default_level=logging.DEBUG)

    main()
