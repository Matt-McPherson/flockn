extends SceneTree
## Offline import / playback test only; no render output or game writes.
var failures := 0

func check(ok: bool, tag: String):
	if not ok:
		failures += 1
		printerr('FAIL: ',tag)

func _init():
	verify.call_deferred()

func verify():
	var inputs=OS.get_cmdline_user_args()
	check(inputs.size()>0,'expected GLB paths')
	for path in inputs:
		var gltf=GLTFDocument.new()
		var state=GLTFState.new()
		var code=gltf.append_from_file(path,state)
		check(code==OK,'append_from_file '+path)
		if code!=OK:continue
		var actor=gltf.generate_scene(state,30.,false,false)
		root.add_child(actor)
		var animation: AnimationPlayer = actor.get_node('AnimationPlayer')
		animation.callback_mode_process=AnimationMixer.ANIMATION_CALLBACK_MODE_PROCESS_MANUAL
		var sk: Skeleton3D = actor.find_children('*','Skeleton3D',true,false)[0]
		var model: MeshInstance3D = actor.find_children('*','MeshInstance3D',true,false)[0]
		check(sk.get_bone_count()==60 and model.skin.get_bind_count()==60,'60 binds')
		var faces=0
		var verts=0
		check(model.mesh.get_surface_count()==3,'3 surfaces')
		for k in model.mesh.get_surface_count():
			var arrays=model.mesh.surface_get_arrays(k)
			var n=arrays[Mesh.ARRAY_VERTEX].size()
			faces+=int(arrays[Mesh.ARRAY_INDEX].size()/3.)
			verts+=n
			check(arrays[Mesh.ARRAY_WEIGHTS].size()==n*4,'skin data')
			check(arrays[Mesh.ARRAY_TANGENT].size()==n*4,'tangents')
			var mat=model.mesh.surface_get_material(k)
			check(mat.albedo_texture!=null,'base color')
			check(mat.normal_enabled and mat.normal_texture!=null,'normal map')
		check(faces==3000,'3000 triangles')
		var wrist=sk.find_bone('wrist_L')
		var foot=sk.find_bone('foot_R')
		var planted=sk.get_bone_global_rest(foot).origin
		var lo=INF;var hi=-INF;var drift=0.;var samples=0
		for clip in ['Perch','Launch','Fly','Glide','Land']:
			check(animation.has_animation(clip),'missing '+clip)
			if not animation.has_animation(clip):continue
			animation.play(clip)
			for i in roundi(animation.get_animation(clip).length*30.)+1:
				animation.seek(i/30.,true);animation.advance(0.)
				samples+=1
				var h=sk.get_bone_global_pose(wrist).origin.y
				check(is_finite(h),'wrist '+clip)
				if clip=='Fly':lo=minf(lo,h);hi=maxf(hi,h)
				if clip=='Perch':drift=maxf(drift,planted.distance_to(sk.get_bone_global_pose(foot).origin))
		check(samples==237 and hi-lo>.15 and drift<.0001,'pose tests')
		print(path.get_file(),': triangles=',faces,' vertices=',verts,' joints=',sk.get_bone_count(),
			' samples=',samples,' wrist_travel_m=',hi-lo,' foot_drift_mm=',drift*1000.,' clips=',animation.get_animation_list())
		actor.free()
	print('ENGINE_FAILURES=',failures)
	quit(1 if failures else 0)
