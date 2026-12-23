"""端侧与服务端共用的转角计算。图像坐标中顺时针为正。"""
import math


def in_zone(box, zone):
    if box is None or zone is None:
        return False
    x, y, w, h = zone
    return (x <= (box[0]+box[2])/2 < x+w and y <= (box[1]+box[3])/2 < y+h)


def stable_axis(counter, box):
    """在首次检测中心固定转轴。明显平移时断开角度并重新定位。"""
    x, y, u, v = box
    center = ((x+u)/2, (y+v)/2)
    if counter.center is None:
        counter.center = center
    elif math.dist(center, counter.center) > max(4, min(u-x, v-y)*0.12):
        counter.center = center
        counter.last_angle = counter.last_time = None
        counter.seen = False
        return False
    return True


def sample(counter, angle, now):
    prev, stamp = counter.last_angle, counter.last_time
    counter.last_angle, counter.last_time = angle, now
    if prev is None or stamp is None:
        return
    delta = (angle - prev + math.pi) % math.tau - math.pi
    if not 0 < now - stamp <= counter.gap_seconds or abs(delta) > counter.jump_rad:
        return
    signed = delta * counter.dir_sign
    counter.total_rad += max(0.0, signed)
    counter.loose_rad += max(0.0, -signed)


def net_turns(counter):
    return max(0.0, (counter.total_rad - counter.loose_rad) / math.tau)

class TopPlacement:
    """罗盘在装配区内稳定出现后，用其安装位置约束顶盖。"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.anchor = None
        self.observations = 0

    def select(self, parts, zone):
        inside = [(name, box) for name, box in parts if in_zone(box, zone)]
        tops = [b for name, b in inside if name == "top"]
        disks = [b for name, b in inside if name == "compass"]
        if not tops and len(disks) == 1:
            x, y, u, v = disks[0]
            axis = ((x+u)/2, (y+v)/2)
            if self.anchor is None or math.dist(axis, self.anchor) > self.limit:
                self.anchor = axis
                self.limit = max(5, min(u-x, v-y)*0.35)
                self.observations = 0
            self.observations += 1
        if self.observations < 2 or len(tops) != 1:
            return None
        x, y, u, v = tops[0]
        if math.dist(((x+u)/2, (y+v)/2), self.anchor) <= self.limit:
            return tops[0]
        return None
