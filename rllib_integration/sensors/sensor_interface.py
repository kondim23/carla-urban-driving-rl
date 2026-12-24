#!/usr/bin/env python

import queue

class SensorInterface(object):
    """
    Class used to handle all the sensor data management
    """

    def __init__(self):
        self._sensors = {}  # {name: Sensor object}
        self._data_buffers = queue.Queue()
        self._queue_timeout = 10

        self._event_sensors = {}
        self._event_data_buffers = queue.Queue()

    @property
    def sensors(self):
        sensors = self._sensors.copy()
        sensors.update(self._event_sensors)
        return sensors

    def destroy(self):
        for sensor in self.sensors.values():
            sensor.destroy()
        self._data_buffers = queue.Queue()
        self._event_data_buffers = queue.Queue()

    def register(self, name, sensor):
        """Adds a specific sensor to the class"""
        if sensor.is_event_sensor():
            self._event_sensors[name] = sensor
        else:
            self._sensors[name] = sensor

    def get_data(self, frame, has_images=True):
        """
        Returns the data of all the registered sensors as a dictionary {sensor_name: sensor_data}.
        Without 'has_images', this tick has no images and only the events are returned.
        """
        try:
            data_dict = {}
            while has_images and len(data_dict.keys()) < len(self._sensors.keys()):
                sensor_data = self._data_buffers.get(True, self._queue_timeout)
                if sensor_data[1] != frame:
                    raise RuntimeError("{} sent data of tick {}, but tick {} was expected".format(
                        sensor_data[0], sensor_data[1], frame))
                data_dict[sensor_data[0]] = (sensor_data[1], sensor_data[2])

        except queue.Empty:
            raise RuntimeError("A sensor took too long to send their data")

        for event_sensor in self._event_sensors:
            try:
                sensor_data = self._event_data_buffers.get_nowait()
                data_dict[sensor_data[0]] = (sensor_data[1], sensor_data[2])
            except queue.Empty:
                pass
        # print("Data buffer: {}".format(len(self._data_buffers.queue)))
        # print("Event data buffer: {}".format(len(self._event_data_buffers.queue)))
        return data_dict
