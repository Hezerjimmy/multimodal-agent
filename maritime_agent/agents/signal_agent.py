class SignalAgent:

    def __init__(self):
        pass

    def parse_ais(self, ais_dict):

        structured = {
            'mmsi': ais_dict.get('mmsi'),
            'speed': ais_dict.get('speed'),
            'heading': ais_dict.get('heading'),
            'longitude': ais_dict.get('longitude'),
            'latitude': ais_dict.get('latitude'),
            'ship_type': ais_dict.get('ship_type')
        }

        return structured
