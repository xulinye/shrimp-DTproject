# Ultralytics YOLO 🚀, AGPL-3.0 license

import numpy as np

from ..utils import LOGGER
from ..utils.ops import xywh2ltwh
from .basetrack import BaseTrack, TrackState
from .utils import matching
from .utils.kalman_filter import KalmanFilterXYAH


class STrack(BaseTrack):
    """
    Single object tracking representation that uses Kalman filtering for state estimation.

    This class is responsible for storing all the information regarding individual tracklets and performs state updates
    and predictions based on Kalman filter.

    Attributes:
        shared_kalman (KalmanFilterXYAH): Shared Kalman filter that is used across all STrack instances for prediction.
        _tlwh (np.ndarray): Private attribute to store top-left corner coordinates and width and height of bounding box.
        kalman_filter (KalmanFilterXYAH): Instance of Kalman filter used for this particular object track.
        mean (np.ndarray): Mean state estimate vector.
        covariance (np.ndarray): Covariance of state estimate.
        is_activated (bool): Boolean flag indicating if the track has been activated.
        score (float): Confidence score of the track.
        tracklet_len (int): Length of the tracklet.
        cls (any): Class label for the object.
        idx (int): Index or identifier for the object.
        frame_id (int): Current frame ID.
        start_frame (int): Frame where the object was first detected.

    Methods:
        predict(): Predict the next state of the object using Kalman filter.
        multi_predict(stracks): Predict the next states for multiple tracks.
        multi_gmc(stracks, H): Update multiple track states using a homography matrix.
        activate(kalman_filter, frame_id): Activate a new tracklet.
        re_activate(new_track, frame_id, new_id): Reactivate a previously lost tracklet.
        update(new_track, frame_id): Update the state of a matched track.
        convert_coords(tlwh): Convert bounding box to x-y-aspect-height format.
        tlwh_to_xyah(tlwh): Convert tlwh bounding box to xyah format.
    """

    shared_kalman = KalmanFilterXYAH()

    def __init__(self, xywh, score, cls):
        """Initialize new STrack instance."""
        super().__init__()
        # xywh+idx or xywha+idx
        assert len(xywh) in {5, 6}, f"expected 5 or 6 values but got {len(xywh)}"
        self._tlwh = np.asarray(xywh2ltwh(xywh[:4]), dtype=np.float32) # 轨迹属性
        self.kalman_filter = None
        self.mean, self.covariance = None, None
        self.is_activated = False #是否为活跃轨迹 True:追踪了两帧以上的轨迹

        self.score = score
        self.tracklet_len = 0 # 被跟踪的次数
        self.cls = cls
        self.idx = xywh[-1] # 唯一标识该轨迹
        self.angle = xywh[4] if len(xywh) == 6 else None

    def predict(self):
        """Predicts mean and covariance using Kalman filter."""
        mean_state = self.mean.copy()
        # 轨迹状态不是 TrackState.Tracked（即未被跟踪），则将速度设为0(不考虑运动预测)
        if self.state != TrackState.Tracked: 
            mean_state[7] = 0
        self.mean, self.covariance = self.kalman_filter.predict(mean_state, self.covariance) # Kalman filter更新均值方差

    @staticmethod
    def multi_predict(stracks):
        """Perform multi-object predictive tracking using Kalman filter for given stracks."""
        if len(stracks) <= 0:
            return
        multi_mean = np.asarray([st.mean.copy() for st in stracks])
        multi_covariance = np.asarray([st.covariance for st in stracks])
        for i, st in enumerate(stracks):
            if st.state != TrackState.Tracked:
                multi_mean[i][7] = 0
        multi_mean, multi_covariance = STrack.shared_kalman.multi_predict(multi_mean, multi_covariance)
        for i, (mean, cov) in enumerate(zip(multi_mean, multi_covariance)):
            stracks[i].mean = mean
            stracks[i].covariance = cov

    @staticmethod
    def multi_gmc(stracks, H=np.eye(2, 3)):
        """Update state tracks positions and covariances using a homography matrix."""
        '''使用一个齐次变换矩阵(homography matrix)，当相机发生平移或者旋转时，对跟踪的目标进行几何校正。'''
        if len(stracks) > 0:
            multi_mean = np.asarray([st.mean.copy() for st in stracks])
            multi_covariance = np.asarray([st.covariance for st in stracks])

            R = H[:2, :2] # 从齐次变换矩阵 H 中提取旋转矩阵部分
            R8x8 = np.kron(np.eye(4, dtype=float), R) #Kronecker乘积将旋转矩阵扩展到8x8的大小。因为每个轨迹的状态向量是8维的，包含位置、速度等信息
            t = H[:2, 2] # 从齐次变换矩阵 H 中提取平移向量

            # 使用 R8x8 更新轨迹的mean和covariance
            for i, (mean, cov) in enumerate(zip(multi_mean, multi_covariance)):
                mean = R8x8.dot(mean)
                mean[:2] += t
                cov = R8x8.dot(cov).dot(R8x8.transpose())

                stracks[i].mean = mean
                stracks[i].covariance = cov

    def activate(self, kalman_filter, frame_id):
        """Start a new tracklet."""
        self.kalman_filter = kalman_filter
        self.track_id = self.next_id() # new object 跟踪id +1
        self.mean, self.covariance = self.kalman_filter.initiate(self.convert_coords(self._tlwh)) #初始化卡尔曼滤波均值和方差

        self.tracklet_len = 0 #跟踪的次数设为0
        self.state = TrackState.Tracked #状态设为 被跟踪
        if frame_id == 1:
            self.is_activated = True #第一帧默认为活跃轨迹
        self.frame_id = frame_id
        self.start_frame = frame_id

    def re_activate(self, new_track, frame_id, new_id=False):
        """Reactivates a previously lost track with a new detection."""
        '''将先前丢失的轨迹状态 改为 活跃'''
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, self.convert_coords(new_track.tlwh)
        )
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        self.is_activated = True
        self.frame_id = frame_id
        if new_id:
            self.track_id = self.next_id() #新轨迹 new id
        self.score = new_track.score
        self.cls = new_track.cls
        self.angle = new_track.angle
        self.idx = new_track.idx

    def update(self, new_track, frame_id):
        """
        Update the state of a matched track.

        Args:
            new_track (STrack): The new track containing updated information.
            frame_id (int): The ID of the current frame.
        """
        self.frame_id = frame_id
        self.tracklet_len += 1 #跟踪次数+1
 
        new_tlwh = new_track.tlwh  #新的目标框

        # 根据当前位置预测新的mean,covariance
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, self.convert_coords(new_tlwh)
        )
        self.state = TrackState.Tracked
        self.is_activated = True

        self.score = new_track.score
        self.cls = new_track.cls
        self.angle = new_track.angle
        self.idx = new_track.idx

    def convert_coords(self, tlwh):
        """Convert a bounding box's top-left-width-height format to its x-y-aspect-height equivalent."""
        return self.tlwh_to_xyah(tlwh)

    @property
    def tlwh(self):
        """Get current position in bounding box format (top left x, top left y, width, height)."""
        if self.mean is None:
            return self._tlwh.copy()
        ret = self.mean[:4].copy()
        ret[2] *= ret[3]
        ret[:2] -= ret[2:] / 2
        return ret

    @property
    def xyxy(self):
        """Convert bounding box to format (min x, min y, max x, max y), i.e., (top left, bottom right)."""
        ret = self.tlwh.copy()
        ret[2:] += ret[:2]
        return ret

    @staticmethod
    def tlwh_to_xyah(tlwh):
        """Convert bounding box to format (center x, center y, aspect ratio, height), where the aspect ratio is width /
        height.
        """
        ret = np.asarray(tlwh).copy()
        ret[:2] += ret[2:] / 2
        ret[2] /= ret[3]
        return ret

    @property
    def xywh(self):
        """Get current position in bounding box format (center x, center y, width, height)."""
        ret = np.asarray(self.tlwh).copy()
        ret[:2] += ret[2:] / 2
        return ret

    @property
    def xywha(self):
        """Get current position in bounding box format (center x, center y, width, height, angle)."""
        if self.angle is None:
            LOGGER.warning("WARNING ⚠️ `angle` attr not found, returning `xywh` instead.")
            return self.xywh
        return np.concatenate([self.xywh, self.angle[None]])

    @property
    def result(self):
        """Get current tracking results."""
        coords = self.xyxy if self.angle is None else self.xywha
        return coords.tolist() + [self.track_id, self.score, self.cls, self.idx]

    def __repr__(self):
        """Return a string representation of the BYTETracker object with start and end frames and track ID."""
        return f"OT_{self.track_id}_({self.start_frame}-{self.end_frame})"


class BYTETracker:
    """
    BYTETracker: A tracking algorithm built on top of YOLOv8 for object detection and tracking.

    The class is responsible for initializing, updating, and managing the tracks for detected objects in a video
    sequence. It maintains the state of tracked, lost, and removed tracks over frames, utilizes Kalman filtering for
    predicting the new object locations, and performs data association.

    is_activated:追踪了两帧以上的目标框

    Attributes:
        tracked_stracks (list[STrack]): List of successfully activated tracks.
        lost_stracks (list[STrack]): List of lost tracks.
        removed_stracks (list[STrack]): List of removed tracks.
        frame_id (int): The current frame ID.
        args (namespace): Command-line arguments.
        max_time_lost (int): The maximum frames for a track to be considered as 'lost'.
        kalman_filter (object): Kalman Filter object.

    Methods:
        update(results, img=None): Updates object tracker with new detections.
        get_kalmanfilter(): Returns a Kalman filter object for tracking bounding boxes.
        init_track(dets, scores, cls, img=None): Initialize object tracking with detections.
        get_dists(tracks, detections): Calculates the distance between tracks and detections.
        multi_predict(tracks): Predicts the location of tracks.
        reset_id(): Resets the ID counter of STrack.
        joint_stracks(tlista, tlistb): Combines two lists of stracks.
        sub_stracks(tlista, tlistb): Filters out the stracks present in the second list from the first list.
        remove_duplicate_stracks(stracksa, stracksb): Removes duplicate stracks based on IoU.
    """

    def __init__(self, args, frame_rate=30):
        """Initialize a YOLOv8 object to track objects with given arguments and frame rate."""
        self.tracked_stracks = []  # type: list[STrack]  # 跟踪序列
        self.lost_stracks = []  # type: list[STrack]   # 丢失序列
        self.removed_stracks = []  # type: list[STrack] # 移除轨迹序列

        self.frame_id = 0  # 帧号
        self.args = args
        self.max_time_lost = int(frame_rate / 30.0 * args.track_buffer) # 超过多少帧确认丢失
        self.kalman_filter = self.get_kalmanfilter() # 卡尔曼滤波器的定义
        self.reset_id()

    def update(self, results, img=None):
        """Updates object tracker with new detections and returns tracked object bounding boxes."""
        self.frame_id += 1
        activated_stracks = [] # 当前帧匹配到的持续追踪的轨迹(活跃轨迹) 
        refind_stracks = [] # 对象丢失后重新检测到(不活跃轨迹)
        lost_stracks = [] # 丢失轨迹但并未从轨迹序列中移除
        removed_stracks = [] #需要移除的轨迹

        scores = results.conf
        bboxes = results.xywhr if hasattr(results, "xywhr") else results.xywh
        # Add index
        bboxes = np.concatenate([bboxes, np.arange(len(bboxes)).reshape(-1, 1)], axis=-1)
        cls = results.cls

        remain_inds = scores >= self.args.track_high_thresh
        inds_low = scores > self.args.track_low_thresh
        inds_high = scores < self.args.track_high_thresh

        inds_second = inds_low & inds_high # 筛选 low<score<high
        dets_second = bboxes[inds_second]
        dets = bboxes[remain_inds]  # 筛选 score>=high 的检测框
        scores_keep = scores[remain_inds]  
        scores_second = scores[inds_second]
        cls_keep = cls[remain_inds]
        cls_second = cls[inds_second]

        # 为每个score大于high_thresh的目标框初始化一个轨迹
        detections = self.init_track(dets, scores_keep, cls_keep, img)

        # -----------Step 1: Add newly detected tracklets to tracked_stracks-----------

        unconfirmed = []  #未确认的框
        tracked_stracks = []  # type: list[STrack]  #历史帧已跟踪的轨迹
        # 遍历已跟踪的轨迹(活跃和不活跃)
        for track in self.tracked_stracks:
            if not track.is_activated: # 不活跃轨迹 加入unconfirmed
                unconfirmed.append(track)
            else:
                tracked_stracks.append(track)


        # -----------Step 2: First association, with high score detection boxes-----------

        # 第一次匹配(high)，将tracker_stracks和lost_tracks合并 (当前帧的预测框和之前未匹配到轨迹的bbox)
        strack_pool = self.joint_stracks(tracked_stracks, self.lost_stracks)

        # Predict the current location with KF 预测每个轨迹在当前帧的mean和convariance
        self.multi_predict(strack_pool)
        if hasattr(self, "gmc") and img is not None:
            warp = self.gmc.apply(img, dets)
            STrack.multi_gmc(strack_pool, warp)
            STrack.multi_gmc(unconfirmed, warp)

        # 计算strack_pool和detections(score>high_thresh)的iou_distance(代价矩阵)
        dists = self.get_dists(strack_pool, detections)

        # 利用匈牙利算法进行匹配,match_thresh = 0.8过滤较小的iou,得到matches, u_track, u_detection
        # matches: 已跟踪的轨迹 匹配上 当前帧 检测出来的轨迹
        # u_track: 已跟踪的轨迹 未匹配上 当前帧 检测出来的轨迹
        # u_detection: 当前帧 检测出来的轨迹 未匹配上 已跟踪的轨迹
        matches, u_track, u_detection = matching.linear_assignment(dists, thresh=self.args.match_thresh)

        # 遍历匹配上的轨迹
        for itracked, idet in matches:  # matches = [itracked, idet] 第几个轨迹匹配第几个目标框
            track = strack_pool[itracked]   # strack_pool中第itracked个轨迹
            det = detections[idet]          # 当前帧检测出来的第idet个轨迹
            if track.state == TrackState.Tracked:
                # 当前轨迹state为Tracked已跟踪，更新当前track的mean、convariance,将self.is_activated设置为True，跟踪长度+1   activated_stracks
                track.update(det, self.frame_id)
                activated_stracks.append(track)
            else:
                # 更新mean, covariance ,is_activated 设置为 True, 跟踪长度初始化为0   refind_stracks
                track.re_activate(det, self.frame_id, new_id=False)
                refind_stracks.append(track)


        # -----------Step 3: Second association, with low score detection boxes association the untrack to the low score detections-----------

        # 第二次匹配,和低分的矩阵进行匹配
        detections_second = self.init_track(dets_second, scores_second, cls_second, img) 

        # 找到第一次没有匹配上的轨迹 ，但状态为已跟踪的轨迹(由于运动、遮挡，导致轨迹匹配度较小)
        r_tracked_stracks = [strack_pool[i] for i in u_track if strack_pool[i].state == TrackState.Tracked] 

        # TODO 
        # 计算 r_tracked_stracks 与 detections_second (低分轨迹)之间的IOU
        dists = matching.iou_distance(r_tracked_stracks, detections_second)
        matches, u_track, u_detection_second = matching.linear_assignment(dists, thresh=0.5) # 匈牙利匹配

        for itracked, idet in matches:
            track = r_tracked_stracks[itracked]
            det = detections_second[idet]
            if track.state == TrackState.Tracked:
                # 第一次匹配中未匹配到的轨迹 与 低分轨迹匹配上
                track.update(det, self.frame_id)
                activated_stracks.append(track)
            else:
                track.re_activate(det, self.frame_id, new_id=False)
                refind_stracks.append(track)

        # 遍历u_track（第二次匹配也没匹配到的轨迹），state不是Lost的轨迹，调用mark_losk方法，并加入lost_stracks，等待下一帧匹配
        for it in u_track:
            track = r_tracked_stracks[it]
            if track.state != TrackState.Lost:
                track.mark_lost()   # 将状态标记为 Lost 在下一帧中会继续进行匹配，如本函数开始时 合并已跟踪的轨迹以及丢失的轨迹
                lost_stracks.append(track)


        # Deal with unconfirmed tracks, usually tracks with only one beginning frame
        # 尝试匹配中途第一次出现的轨迹(新轨迹)
        # 当前帧的目标框会优先和长期存在的轨迹（包括持续追踪的和断追的轨迹）匹配，再和只出现过一次的目标框匹配
        detections = [detections[i] for i in u_detection] 

        dists = self.get_dists(unconfirmed, detections)  # 新轨迹与 历史未被确认(状态为Lost)的轨迹匹配

        matches, u_unconfirmed, u_detection = matching.linear_assignment(dists, thresh=0.7)
        for itracked, idet in matches:
            # 丢失的轨迹重新找回
            unconfirmed[itracked].update(detections[idet], self.frame_id)
            activated_stracks.append(unconfirmed[itracked])

        # 遍历第二次匹配中，历史轨迹没有与当前帧检测出来的轨迹相匹配的轨迹
        for it in u_unconfirmed:
            track = unconfirmed[it]
            track.mark_removed() # 中途出现一次的轨迹和当前目标框匹配失败,删除该轨迹,状态设置为Removed
            removed_stracks.append(track)


        # -----------Step 4: Init new stracks-----------
        # 遍历u_detection（前两步都没匹配成功的目标框），对于score大于new_track_thresh(预先设定的参数)的，被认为是新目标，赋予新的id
        for inew in u_detection:
            track = detections[inew] 
            if track.score < self.args.new_track_thresh:
                continue
            track.activate(self.kalman_filter, self.frame_id) # 只有第一帧新建的轨迹会默认标记为is_activate=True，其他帧不会
            activated_stracks.append(track) #把新的轨迹加入到当前活跃轨迹中


        # -----------Step 5: Update state-----------
        # 遍历lost_stracks，对于丢失超过max_time_lost(30)的轨迹，确认移除
        for track in self.lost_stracks:
            if self.frame_id - track.end_frame > self.max_time_lost:
                track.mark_removed()
                removed_stracks.append(track)

        # 筛选出state为Tracked的轨迹(即已跟踪的轨迹)
        self.tracked_stracks = [t for t in self.tracked_stracks if t.state == TrackState.Tracked]
        self.tracked_stracks = self.joint_stracks(self.tracked_stracks, activated_stracks)  #当前帧的活跃轨迹 + 第一次出现的活跃轨迹
        self.tracked_stracks = self.joint_stracks(self.tracked_stracks, refind_stracks)  # add 重新找到的轨迹

        # 去除lost_stracks中 tracked_stracks和removed_stracks中存在的轨迹，并将本帧新发现的 lost_stracks 添加到 self.lost_stracks
        self.lost_stracks = self.sub_stracks(self.lost_stracks, self.tracked_stracks )
        self.lost_stracks.extend(lost_stracks)
        self.lost_stracks = self.sub_stracks(self.lost_stracks, self.removed_stracks)

        # 去除重复轨迹 (remove_duplicate_stracks：计算iou_distance，对于iou_distance<0.15的认为是同一个轨迹)
        self.tracked_stracks, self.lost_stracks = self.remove_duplicate_stracks(self.tracked_stracks, self.lost_stracks) 
        self.removed_stracks.extend(removed_stracks)
        if len(self.removed_stracks) > 1000:
            self.removed_stracks = self.removed_stracks[-999:]  # clip remove stracks to 1000 maximum
        
        # tracked_stracks中所有的活跃轨迹作为输出
        return np.asarray([x.result for x in self.tracked_stracks if x.is_activated], dtype=np.float32)

    def get_kalmanfilter(self):
        """Returns a Kalman filter object for tracking bounding boxes."""
        return KalmanFilterXYAH()

    def init_track(self, dets, scores, cls, img=None):
        """Initialize object tracking with detections and scores using STrack algorithm."""
        return [STrack(xyxy, s, c) for (xyxy, s, c) in zip(dets, scores, cls)] if len(dets) else []  # detections

    def get_dists(self, tracks, detections):
        """Calculates the distance between tracks and detections using IoU and fuses scores."""
        dists = matching.iou_distance(tracks, detections)
        # TODO: mot20
        # if not self.args.mot20:
        dists = matching.fuse_score(dists, detections)
        return dists

    def multi_predict(self, tracks):
        """Returns the predicted tracks using the YOLOv8 network."""
        STrack.multi_predict(tracks)

    @staticmethod
    def reset_id():
        """Resets the ID counter of STrack."""
        STrack.reset_id()

    def reset(self):
        """Reset tracker."""
        self.tracked_stracks = []  # type: list[STrack]
        self.lost_stracks = []  # type: list[STrack]
        self.removed_stracks = []  # type: list[STrack]
        self.frame_id = 0
        self.kalman_filter = self.get_kalmanfilter()
        self.reset_id()

    @staticmethod
    def joint_stracks(tlista, tlistb):
        """Combine two lists of stracks into a single one."""
        exists = {}
        res = []
        for t in tlista:
            exists[t.track_id] = 1
            res.append(t)
        for t in tlistb:
            tid = t.track_id
            if not exists.get(tid, 0):
                exists[tid] = 1
                res.append(t)
        return res

    @staticmethod
    def sub_stracks(tlista, tlistb):
        """DEPRECATED CODE in https://github.com/ultralytics/ultralytics/pull/1890/
        stracks = {t.track_id: t for t in tlista}
        for t in tlistb:
            tid = t.track_id
            if stracks.get(tid, 0):
                del stracks[tid]
        return list(stracks.values())
        """
        track_ids_b = {t.track_id for t in tlistb}
        return [t for t in tlista if t.track_id not in track_ids_b]

    @staticmethod
    def remove_duplicate_stracks(stracksa, stracksb):
        """Remove duplicate stracks with non-maximum IoU distance."""
        pdist = matching.iou_distance(stracksa, stracksb)
        pairs = np.where(pdist < 0.15)
        dupa, dupb = [], []
        for p, q in zip(*pairs):
            timep = stracksa[p].frame_id - stracksa[p].start_frame
            timeq = stracksb[q].frame_id - stracksb[q].start_frame
            if timep > timeq: # 对比该轨迹在track_stracks和lost_stracks的跟踪帧数和长短，仅保留长的那个
                dupb.append(q)
            else:
                dupa.append(p)
        resa = [t for i, t in enumerate(stracksa) if i not in dupa]
        resb = [t for i, t in enumerate(stracksb) if i not in dupb]
        return resa, resb
