extends SceneTree

var folder: String
var meta: Dictionary
var failures = 0
var pups = {}

func _init():
	go.call_deferred()

func go():
	var args = OS.get_cmdline_user_args()
	if args.size() != 1:
		push_error("Expected an absolute path to the GLB output directory")
		quit(1)
		return
	folder = args[0]
	meta = JSON.parse_string(FileAccess.get_file_as_string(folder.path_join("clips.json")))
	for key in ["Master", "Game"]:
		load_model(key)
		if not pups.has(key):
			return
		audit(key)
	print("Failures: ", failures)
	quit(int(failures > 0))

func check(ok,note):
	if not ok:
		if failures<10: print('FAIL ',note)
		failures+=1

func load_model(key):
	var doc=GLTFDocument.new();var state=GLTFState.new()
	if doc.append_from_file(folder.path_join('Flint'+key+'.glb'),state)!=OK:
		quit(1);return
	var obj=doc.generate_scene(state,60.,false,false)
	root.add_child(obj)
	var player=obj.get_node('AnimationPlayer')
	player.callback_mode_process=AnimationMixer.ANIMATION_CALLBACK_MODE_PROCESS_MANUAL
	var sk=obj.find_children('*','Skeleton3D',true,false)[0]
	var mesh=obj.find_children('*','MeshInstance3D',true,false)[0]
	mesh.extra_cull_margin=5.
	pups[key]={'player':player,'sk':sk,'model':obj,'mesh':mesh}
	obj.visible=false

func pose(key,clip,f):
	var h=pups[key];h.player.play(clip);h.player.seek(f/meta.fps,true);h.player.advance(0.)
	h.sk.force_update_all_bone_transforms()

func audit(key):
	var h=pups[key];var sk=h.sk;var mesh=h.mesh
	var count=sk.get_bone_count();var steps=0;var tris=0;var verts=0
	check(count==meta.rig and mesh.skin.get_bind_count()==count,'skeleton')
	for i in mesh.mesh.get_surface_count():
		var data=mesh.mesh.surface_get_arrays(i);var n=data[Mesh.ARRAY_VERTEX].size()
		check(data[Mesh.ARRAY_WEIGHTS].size()==4*n,'weights');verts+=n;tris+=int(data[Mesh.ARRAY_INDEX].size()/3.)
	var drift=0.;var blink=0.;var tail=0.;var legs=[];var lowest=0.
	for bone in ['frontPawL','frontPawR','rearPawL','rearPawR']:legs.append(sk.find_bone(bone))
	var lid=sk.find_bone('lidUpperBL');var dock=sk.find_bone('tail7');var jaw=sk.find_bone('jaw');var gape=0.
	for clip in meta.lengths:
		var last=int(meta.lengths[clip])
		check(h.player.has_animation(clip) and absf(h.player.get_animation(clip).length-last/meta.fps)<.0001,clip)
		var start=[]
		for i in last+1:
			pose(key,clip,i);steps+=1
			for j in count:
				var t=sk.get_bone_global_pose(j)
				check(t.is_finite(),clip)
				if i==0:start.append(t)
				if i==last:check(t.origin.distance_to(start[j].origin)<.0002 and t.basis.x.distance_to(start[j].basis.x)<.0004,clip+' closure')
			for j in legs:
				var d=sk.get_bone_global_pose(j).origin-sk.get_bone_global_rest(j).origin
				if clip=='Idle':drift=maxf(drift,d.length())
				lowest=minf(lowest,d.y)
			blink=maxf(blink,sk.get_bone_pose_rotation(lid).get_angle())
			gape=maxf(gape,sk.get_bone_pose_rotation(jaw).get_angle())
			tail=maxf(tail,(sk.get_bone_global_pose(dock).origin-sk.get_bone_global_rest(dock).origin).length())
	check(drift<.0001 and lowest>-.0001 and blink>.1 and tail>.025 and gape>.22,'motion')
	print('JAW ',key,' degrees=',rad_to_deg(gape))
	print('RESULT ',key,' bones=',count,' vertices=',verts,' tris=',tris,' frames=',steps,' idle_drift_mm=',drift*1000.,' paw_y_delta_mm=',lowest*1000.,' blink_deg=',rad_to_deg(blink),' tail_m=',tail)
