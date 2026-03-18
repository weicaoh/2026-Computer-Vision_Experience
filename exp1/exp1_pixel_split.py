from pathlib import Path

import cv2
import numpy as np


def _create_writer(output_path: Path, fps: float, out_size: tuple[int, int]):
	# 编码器选择函数，按顺序尝试多种编码器
	codec_candidates = ["avc1", "H264", "mp4v", "XVID", "MJPG"]
	writer = None
	used_codec = None

	for codec in codec_candidates:
		fourcc = cv2.VideoWriter_fourcc(*codec)
		candidate = cv2.VideoWriter(str(output_path), fourcc, fps, out_size)
		if candidate.isOpened():
			writer = candidate
			used_codec = codec
			break
		candidate.release()

	if writer is None:
		raise RuntimeError(f"无法创建输出视频(所有编码器尝试失败): {output_path}")

	return writer, used_codec


def process_video(video_path: Path, output_path: Path, history: int = 500, var_threshold: float = 16.0):
	# 单个视频处理函数，将视频通过MOG2背景建模分割运动像素，并输出左右拼接的视频
	cap = cv2.VideoCapture(str(video_path))
	if not cap.isOpened():
		raise FileNotFoundError(f"无法打开视频文件: {video_path}")

	fps = cap.get(cv2.CAP_PROP_FPS)
	if fps <= 1e-6:
		fps = 25.0

	width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
	height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
	out_size = (width * 2, height)

	writer, used_codec = _create_writer(output_path, fps, out_size)

	bg_subtractor = cv2.createBackgroundSubtractorMOG2(
		history=history,
		varThreshold=var_threshold,
		detectShadows=False,
	)

	kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

	frame_count = 0
	motion_ratios = []

	while True:
		ok, frame = cap.read()
		if not ok:
			break

		fg_mask = bg_subtractor.apply(frame)

		# 形态学去噪，降低零散噪点
		fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel, iterations=1)
		fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel, iterations=1)

		motion_pixels = np.count_nonzero(fg_mask == 255)
		total_pixels = fg_mask.size
		motion_ratio = motion_pixels / total_pixels
		motion_ratios.append(motion_ratio)

		fg_mask_bgr = cv2.cvtColor(fg_mask, cv2.COLOR_GRAY2BGR)
		merged = np.hstack((frame, fg_mask_bgr))

		writer.write(merged)
		frame_count += 1

	cap.release()
	writer.release()

	if frame_count == 0:
		raise RuntimeError(f"视频没有可读取帧: {video_path}")

	return {
		"video": video_path.name,
		"output": output_path.name,
		"codec": used_codec,
		"frames": frame_count,
		"motion_mean": float(np.mean(motion_ratios)),
		"motion_std": float(np.std(motion_ratios)),
		"motion_max": float(np.max(motion_ratios)),
	}


def compare_results(stats1: dict, stats2: dict):
	# 输出两端视频的运动像素占比统计对比结果，并给出结论分析
	print("\n=== 运动像素分割效果对比 ===")
	print(
		f"{stats1['video']}: 平均运动像素占比={stats1['motion_mean']:.4f}, "
		f"波动(标准差)={stats1['motion_std']:.4f}, 最大占比={stats1['motion_max']:.4f}"
	)
	print(
		f"{stats2['video']}: 平均运动像素占比={stats2['motion_mean']:.4f}, "
		f"波动(标准差)={stats2['motion_std']:.4f}, 最大占比={stats2['motion_max']:.4f}"
	)

	mean_diff = stats2["motion_mean"] - stats1["motion_mean"]
	std_diff = stats2["motion_std"] - stats1["motion_std"]

	print(
		f"两段视频的平均运动像素占比差异: {mean_diff:.4f}"
	)
	print(
		f"两段视频的运动像素占比波动差异: {std_diff:.4f}"
	)


def main():
	# 主函数，处理两段视频并比较结果，输出分析结论。其中输入视频为video1.mp4和video2.mp4
	base_dir = Path(__file__).resolve().parent
	inputs = [base_dir / "video1.mp4", base_dir / "video2.mp4"]

	all_stats = []
	for in_video in inputs:
		if not in_video.exists():
			raise FileNotFoundError(f"未找到输入视频: {in_video}")

		out_video = in_video.with_name(f"{in_video.stem}_out.mp4")
		print(f"正在处理: {in_video.name} -> {out_video.name}")
		stats = process_video(in_video, out_video)
		print(f"输出编码器: {stats['codec']}")
		all_stats.append(stats)

	compare_results(all_stats[0], all_stats[1])
	print("\n处理完成，输出文件已生成。")


if __name__ == "__main__":
	main()
