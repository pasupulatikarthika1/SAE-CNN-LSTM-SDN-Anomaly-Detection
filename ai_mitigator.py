from os_ken.base import app_manager
from os_ken.controller import ofp_event
from os_ken.controller.handler import (
    CONFIG_DISPATCHER,
    MAIN_DISPATCHER,
    set_ev_cls
)
from os_ken.ofproto import ofproto_v1_3
from os_ken.lib import hub
import json
import os


class AIMitigator(app_manager.OSKenApp):
    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]

    def __init__(self, *args, **kwargs):
        super(AIMitigator, self).__init__(*args, **kwargs)

        self.datapaths = {}
        self.active_flows = {}
        self.decision_file = "results/mitigation_decision.json"

        self.monitor_thread = hub.spawn(self.monitor_decisions)
        self.logger.info("AI Mitigator initialized")

    def state_change(self, ev):
        dp = ev.datapath

        if ev.state == MAIN_DISPATCHER:
            self.datapaths[dp.id] = dp

            # Reapply desired rules after a switch reconnects.
            for key in list(self.active_flows):
                if key[0] == dp.id:
                    del self.active_flows[key]

            self.logger.info("Registered datapath %s", dp.id)

        else:
            self.datapaths.pop(dp.id, None)

            # Force desired rules to be reapplied on reconnection.
            for key in list(self.active_flows):
                if key[0] == dp.id:
                    del self.active_flows[key]

    @set_ev_cls(
        ofp_event.EventOFPStateChange,
        [MAIN_DISPATCHER, CONFIG_DISPATCHER]
    )
    def handle_state_change(self, ev):
        self.state_change(ev)

    def normalize_flow(self, flow):
        return (
            str(flow["src_ip"]),
            str(flow["dst_ip"]),
            int(flow["protocol"]),
            int(flow.get("src_port", 0)),
            int(flow.get("dst_port", 0))
        )

    def match_fields(self, flow):
        src, dst, protocol, src_port, dst_port = flow

        fields = {
            "eth_type": 0x0800,
            "ipv4_src": src,
            "ipv4_dst": dst,
            "ip_proto": protocol
        }

        if protocol == 6:
            if src_port:
                fields["tcp_src"] = src_port
            fields["tcp_dst"] = dst_port

        elif protocol == 17:
            if src_port:
                fields["udp_src"] = src_port
            fields["udp_dst"] = dst_port

        else:
            raise ValueError(
                "Unsupported IP protocol for mitigation: {}".format(
                    protocol
                )
            )

        return fields

    def install_drop(self, dp, flow):
        parser = dp.ofproto_parser
        fields = self.match_fields(flow)
        match = parser.OFPMatch(**fields)

        mod = parser.OFPFlowMod(
            datapath=dp,
            priority=100,
            match=match,
            instructions=[],
            idle_timeout=0,
            hard_timeout=0
        )

        dp.send_msg(mod)

        self.logger.info(
            "DROP rule installed on switch %s: %s",
            dp.id, match
        )

    def remove_drop(self, dp, flow):
        parser = dp.ofproto_parser
        ofproto = dp.ofproto

        fields = self.match_fields(flow)
        match = parser.OFPMatch(**fields)

        mod = parser.OFPFlowMod(
            datapath=dp,
            command=ofproto.OFPFC_DELETE_STRICT,
            table_id=0,
            priority=100,
            match=match,
            out_port=ofproto.OFPP_ANY,
            out_group=ofproto.OFPG_ANY
        )

        dp.send_msg(mod)

        self.logger.info(
            "DROP rule removed on switch %s: %s",
            dp.id, match
        )

    def read_attack_flows(self):
        if not os.path.exists(self.decision_file):
            return {}

        with open(self.decision_file) as f:
            data = json.load(f)

        if data.get("prediction") != "ATTACK":
            return {}

        raw_flows = data.get("flows")

        # Support the older top-level decision format too.
        if raw_flows is None:
            raw_flows = [data]

        desired = {}

        for item in raw_flows:
            if item.get("prediction", "ATTACK") != "ATTACK":
                continue

            flow = self.normalize_flow(item)
            self.match_fields(flow)
            desired[flow] = flow

        return desired

    def monitor_decisions(self):
        while True:
            try:
                desired = self.read_attack_flows()

                for dp in list(self.datapaths.values()):
                    dpid = dp.id

                    for flow in desired:
                        key = (dpid, flow)

                        if key not in self.active_flows:
                            self.install_drop(dp, flow)
                            self.active_flows[key] = flow

                    for key, flow in list(self.active_flows.items()):
                        if key[0] == dpid and flow not in desired:
                            self.remove_drop(dp, flow)
                            del self.active_flows[key]

            except Exception as e:
                self.logger.error("Mitigation error: %s", e)

            hub.sleep(1)
