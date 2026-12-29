
from os_ken.base import app_manager
from os_ken.controller import ofp_event
from os_ken.controller.handler import (
    MAIN_DISPATCHER,
    DEAD_DISPATCHER,
    set_ev_cls
)
from os_ken.ofproto import ofproto_v1_3
from os_ken.lib import hub
import time


class TrafficMonitor(app_manager.OSKenApp):

    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]

    POLL_INTERVAL = 5

    def __init__(self, *args, **kwargs):
        super(TrafficMonitor, self).__init__(*args, **kwargs)

        self.datapaths = {}
        self.previous_stats = {}

        self.monitor_thread = hub.spawn(self.monitor)

        self.logger.info("Traffic Monitor initialized")

        try:
            from ext1_monitor_bridge import MonitorBridge
            self.ext1_bridge = MonitorBridge(run_name="ext1_mininet_live", enable_onnx=True)
            self.logger.info("EXT1_BRIDGE_READY run=ext1_mininet_live onnx=True")
        except Exception as e:
            self.ext1_bridge = None
            self.logger.warning("EXT1_BRIDGE_INIT_ERR: %s", e)

    @set_ev_cls(
        ofp_event.EventOFPStateChange,
        [MAIN_DISPATCHER, DEAD_DISPATCHER]
    )
    def state_change_handler(self, ev):

        datapath = ev.datapath

        if ev.state == MAIN_DISPATCHER:

            self.datapaths[datapath.id] = datapath

            self.logger.info(
                "Monitoring switch %s",
                datapath.id
            )

        elif ev.state == DEAD_DISPATCHER:

            self.datapaths.pop(datapath.id, None)

            # Remove old statistics for disconnected switch
            keys_to_remove = [
                key for key in self.previous_stats
                if key[0] == datapath.id
            ]

            for key in keys_to_remove:
                del self.previous_stats[key]

            self.logger.info(
                "Switch %s disconnected",
                datapath.id
            )

    def monitor(self):

        while True:

            for datapath in list(self.datapaths.values()):

                parser = datapath.ofproto_parser

                request = parser.OFPFlowStatsRequest(
                    datapath=datapath
                )

                datapath.send_msg(request)

            hub.sleep(self.POLL_INTERVAL)

    @set_ev_cls(
        ofp_event.EventOFPFlowStatsReply,
        MAIN_DISPATCHER
    )
    def flow_stats_reply_handler(self, ev):

        datapath = ev.msg.datapath
        dpid = datapath.id

        current_time = time.monotonic()

        for stat in ev.msg.body:

            # Ignore table-miss flow
            if stat.priority == 0:
                continue

            in_port = stat.match.get('in_port')
            eth_src = stat.match.get('eth_src')
            eth_dst = stat.match.get('eth_dst')

            key = (
                dpid,
                in_port,
                eth_src,
                eth_dst
            )

            current_packets = stat.packet_count
            current_bytes = stat.byte_count

            previous = self.previous_stats.get(key)

            packet_rate = 0.0
            byte_rate = 0.0

            if previous is not None:

                old_packets, old_bytes, old_time = previous

                elapsed = current_time - old_time

                packet_difference = (
                    current_packets - old_packets
                )

                byte_difference = (
                    current_bytes - old_bytes
                )

                # Handle counter resets safely
                if (
                    elapsed > 0
                    and packet_difference >= 0
                    and byte_difference >= 0
                ):

                    packet_rate = (
                        packet_difference / elapsed
                    )

                    byte_rate = (
                        byte_difference / elapsed
                    )

                else:

                    self.logger.warning(
                        "Counter reset detected for flow %s",
                        key
                    )

            # Save latest counters
            self.previous_stats[key] = (
                current_packets,
                current_bytes,
                current_time
            )

            self.logger.info(
                "TRAFFIC | switch=%s | flow=%s | "
                "packets=%s | bytes=%s | "
                "packet_rate=%.2f pps | "
                "byte_rate=%.2f Bps",
                dpid,
                key,
                current_packets,
                current_bytes,
                packet_rate,
                byte_rate
            )
            if getattr(self, "ext1_bridge", None) is not None:
                try:
                    self.ext1_bridge.push_flow_window(
                        flow_key=f"s{dpid}:{key}",
                        pps=float(packet_rate),
                        protocols=["TCP"],
                        syn_ack_ratio=1.0,
                    )
                except Exception as e:
                    self.logger.warning("EXT1_HOOK_ERR: %s", e)
