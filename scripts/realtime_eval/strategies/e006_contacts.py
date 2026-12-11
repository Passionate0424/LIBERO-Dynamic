"""从本步真实接触记录生成快环评测所需的夹持状态。"""


def observe_grasp(env, target_ids, is_robot_geom, geom_name):
    state = {name: {"fingers": set(), "touches_robot": False, "supported": False, "touches_plate": False} for name in target_ids}
    plate = target_ids.get("plate_1", set())
    for index in range(int(env.sim.data.ncon)):
        contact = env.sim.data.contact[index]
        first, second = int(contact.geom1), int(contact.geom2)
        for name, ids in target_ids.items():
            if (first in ids) == (second in ids):
                continue
            other = second if first in ids else first
            if is_robot_geom(env, other):
                state[name]["touches_robot"] = True
                part = geom_name(env, other)
                state[name]["fingers"].update(finger for finger in ("finger1", "finger2") if finger in part)
            else:
                state[name]["supported"] = True
                state[name]["touches_plate"] |= other in plate
    return {name: {"touches_robot": values["touches_robot"],
                   "touches_plate": values["touches_plate"],
                   "dual_finger": len(values["fingers"]) == 2,
                   "supported": values["supported"],
                   "dual_finger_unsupported": len(values["fingers"]) == 2 and not values["supported"]}
            for name, values in state.items()}
