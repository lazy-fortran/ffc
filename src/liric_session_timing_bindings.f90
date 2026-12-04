module liric_session_timing_bindings
    ! Runtime support for the CPU_TIME and SYSTEM_CLOCK intrinsic subroutines
    ! (#2820). Both lower to libc calls through the external ABI:
    !   cpu_time(t)        t = (real) clock() / CLOCKS_PER_SEC
    !   system_clock(n)    n = (int)  time(NULL)
    ! CLOCKS_PER_SEC is 1_000_000 on glibc. time(NULL) returns seconds since
    ! the epoch, always positive, matching gfortran's "real then integer" field
    ! structure. The actual magnitudes are nondeterministic; the conformance
    ! gauntlet compares such programs structurally (see lib_conformance.sh).
    use, intrinsic :: iso_c_binding, only: c_bool, c_char, c_float, c_int, &
        c_int32_t, c_int64_t, c_loc, &
        c_null_ptr, c_ptr
    use liric_session_bindings, only: liric_session_t, lr_error_t, &
        lr_inst_desc_t, lr_operand_desc_t, &
        LR_OP_CALL, LR_OP_TRUNC, LR_OP_SITOFP, &
        LR_OP_FMUL, LR_OP_KIND_VREG, &
        LR_OP_KIND_GLOBAL, LR_OP_KIND_IMM_I64, &
        lr_type_i32_s, lr_type_f32_s, lr_type_f64_s, &
        lr_type_i64_s, lr_type_ptr_s, lr_type_void_s, &
        lr_session_emit, lr_session_intern, &
        status_ok, clear_liric_error, set_empty, &
        require_open_session, to_c_chars
    use liric_session_io_bindings, only: liric_f32_immediate, &
        emit_liric_f32_binary
    implicit none
    private

    logical(c_bool), parameter :: c_false = .false.

    public :: emit_cpu_time_value
    public :: emit_system_clock_value
    public :: emit_random_number_value, emit_random_fill
    public :: emit_random_seed_size
    public :: emit_random_seed_put
    public :: emit_random_seed_get
    public :: emit_random_seed_default

    interface
        function lr_session_declare(handle, name, ret, params, n, vararg, &
                err) result(status) bind(c)
            import :: c_bool, c_char, c_int, c_int32_t, c_ptr, lr_error_t
            type(c_ptr), value :: handle
            character(kind=c_char), intent(in) :: name(*)
            type(c_ptr), value :: ret
            type(c_ptr), value :: params
            integer(c_int32_t), value :: n
            logical(c_bool), value :: vararg
            type(lr_error_t), intent(inout) :: err
            integer(c_int) :: status
        end function lr_session_declare
    end interface

contains

    logical function emit_cpu_time_value(session, result, error_msg)
        ! result (f32) = (real) clock() * (1 / CLOCKS_PER_SEC).
        type(liric_session_t), intent(inout) :: session
        type(lr_operand_desc_t), intent(out) :: result
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: ticks_i64, ticks_f32, scale

        emit_cpu_time_value = .false.
        if (.not. require_open_session(session, error_msg)) return
        if (.not. declare_extern(session, 'clock', &
            lr_type_i64_s(session%handle), error_msg)) return
        if (.not. call_extern_i64(session, 'clock', ticks_i64, error_msg)) return
        if (.not. emit_cast(session, LR_OP_SITOFP, ticks_i64, &
            lr_type_f32_s(session%handle), ticks_f32, &
            error_msg)) return
        scale = liric_f32_immediate(session, 1.0e-6_c_float)
        if (.not. emit_liric_f32_binary(session, LR_OP_FMUL, ticks_f32, scale, &
            result, error_msg)) return
        call set_empty(error_msg)
        emit_cpu_time_value = .true.
    end function emit_cpu_time_value

    logical function emit_system_clock_value(session, result, error_msg)
        ! result (i32) = (int) time(NULL); a positive seconds-since-epoch count.
        type(liric_session_t), intent(inout) :: session
        type(lr_operand_desc_t), intent(out) :: result
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: secs_i64, args(1)

        emit_system_clock_value = .false.
        if (.not. require_open_session(session, error_msg)) return
        if (.not. declare_extern_ptr_arg(session, 'time', &
            lr_type_i64_s(session%handle), &
            error_msg)) return
        args(1) = i64_null_ptr(session)
        if (.not. call_extern(session, 'time', args, &
            lr_type_i64_s(session%handle), 1_c_int32_t, &
            secs_i64, error_msg)) return
        if (.not. emit_cast(session, LR_OP_TRUNC, secs_i64, &
            lr_type_i32_s(session%handle), result, &
            error_msg)) return
        call set_empty(error_msg)
        emit_system_clock_value = .true.
    end function emit_system_clock_value

    logical function emit_random_number_value(session, result, error_msg, &
                                              real8)
        ! result = _ffc_random_f32() or _ffc_random_f64(): a draw in [0,1)
        ! with the full precision of the kind. The generator is left
        ! unseeded, which F2018 permits: the seed is processor dependent and
        ! may repeat the same sequence across runs.
        type(liric_session_t), intent(inout) :: session
        type(lr_operand_desc_t), intent(out) :: result
        character(len=:), allocatable, intent(out) :: error_msg
        logical, intent(in), optional :: real8
        type(lr_operand_desc_t) :: args(0)
        type(c_ptr) :: ret_typ
        character(len=:), allocatable :: name

        emit_random_number_value = .false.
        if (.not. require_open_session(session, error_msg)) return
        name = '_ffc_random_f32'
        ret_typ = lr_type_f32_s(session%handle)
        if (present(real8)) then
            if (real8) then
                name = '_ffc_random_f64'
                ret_typ = lr_type_f64_s(session%handle)
            end if
        end if
        if (.not. declare_extern(session, name, ret_typ, error_msg)) return
        if (.not. call_extern(session, name, args, ret_typ, 0_c_int32_t, result, &
            error_msg)) return
        call set_empty(error_msg)
        emit_random_number_value = .true.
    end function emit_random_number_value

    logical function emit_random_fill(session, address, count, real8, error_msg)
        ! _ffc_random_fill_f32/_f64(address, count): RANDOM_NUMBER for count
        ! contiguous elements starting at address.
        type(liric_session_t), intent(inout) :: session
        type(lr_operand_desc_t), intent(in) :: address, count
        logical, intent(in) :: real8
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: args(2), ignored
        character(len=:), allocatable :: name

        emit_random_fill = .false.
        if (.not. require_open_session(session, error_msg)) return
        name = '_ffc_random_fill_f32'
        if (real8) name = '_ffc_random_fill_f64'
        if (.not. declare_extern(session, name, lr_type_void_s(session%handle), &
            error_msg, [lr_type_ptr_s(session%handle), &
                        lr_type_i64_s(session%handle)])) return
        args = [address, count]
        if (.not. call_extern(session, name, args, lr_type_void_s(session%handle), &
            2_c_int32_t, ignored, error_msg)) return
        call set_empty(error_msg)
        emit_random_fill = .true.
    end function emit_random_fill

    logical function emit_random_seed_size(session, result, error_msg)
        ! result (i32) = _ffc_random_seed_size(), the seed array size the
        ! runtime works with. It is a runtime call rather than a compiled-in
        ! constant so the compiler and its runtime can never disagree on it.
        type(liric_session_t), intent(inout) :: session
        type(lr_operand_desc_t), intent(out) :: result
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: args(0)

        emit_random_seed_size = .false.
        if (.not. require_open_session(session, error_msg)) return
        if (.not. declare_extern(session, '_ffc_random_seed_size', &
            lr_type_i32_s(session%handle), error_msg)) return
        if (.not. call_extern(session, '_ffc_random_seed_size', args, &
            lr_type_i32_s(session%handle), 0_c_int32_t, result, &
            error_msg)) return
        call set_empty(error_msg)
        emit_random_seed_size = .true.
    end function emit_random_seed_size

    logical function emit_random_seed_put(session, address, error_msg)
        ! _ffc_random_seed_put(address): restart the generator from the seed
        ! array whose first element `address` points at.
        type(liric_session_t), intent(inout) :: session
        type(lr_operand_desc_t), intent(in) :: address
        character(len=:), allocatable, intent(out) :: error_msg

        emit_random_seed_put = emit_random_seed_call(session, &
            '_ffc_random_seed_put', address, error_msg)
    end function emit_random_seed_put

    logical function emit_random_seed_get(session, address, error_msg)
        ! _ffc_random_seed_get(address): write the current seed into the seed
        ! array whose first element `address` points at.
        type(liric_session_t), intent(inout) :: session
        type(lr_operand_desc_t), intent(in) :: address
        character(len=:), allocatable, intent(out) :: error_msg

        emit_random_seed_get = emit_random_seed_call(session, &
            '_ffc_random_seed_get', address, error_msg)
    end function emit_random_seed_get

    logical function emit_random_seed_call(session, name, address, error_msg)
        ! Shared shape of the PUT and GET runtime calls: void f(int *).
        type(liric_session_t), intent(inout) :: session
        character(len=*), intent(in) :: name
        type(lr_operand_desc_t), intent(in) :: address
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: args(1), ignored

        emit_random_seed_call = .false.
        if (.not. require_open_session(session, error_msg)) return
        if (.not. declare_extern_ptr_arg(session, name, &
            lr_type_void_s(session%handle), error_msg)) return
        args(1) = address
        if (.not. call_extern(session, name, args, &
            lr_type_void_s(session%handle), 1_c_int32_t, ignored, &
            error_msg)) return
        call set_empty(error_msg)
        emit_random_seed_call = .true.
    end function emit_random_seed_call

    logical function emit_random_seed_default(session, error_msg)
        ! _ffc_random_seed_default(): argument-less RANDOM_SEED, which resets
        ! the generator to the processor's default seed.
        type(liric_session_t), intent(inout) :: session
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: args(0), ignored

        emit_random_seed_default = .false.
        if (.not. require_open_session(session, error_msg)) return
        if (.not. declare_extern(session, '_ffc_random_seed_default', &
            lr_type_void_s(session%handle), error_msg)) return
        if (.not. call_extern(session, '_ffc_random_seed_default', args, &
            lr_type_void_s(session%handle), 0_c_int32_t, ignored, &
            error_msg)) return
        call set_empty(error_msg)
        emit_random_seed_default = .true.
    end function emit_random_seed_default

    function i64_null_ptr(session) result(operand)
        ! A null pointer immediate for the time(NULL) argument.
        type(liric_session_t), intent(in) :: session
        type(lr_operand_desc_t) :: operand

        operand%kind = LR_OP_KIND_IMM_I64
        operand%payload = 0_c_int64_t
        operand%typ = lr_type_ptr_s(session%handle)
        operand%global_offset = 0_c_int64_t
    end function i64_null_ptr

    logical function declare_extern(session, name, ret_typ, error_msg, &
                                    param_types)
        ! Declare an external C function, with no arguments by default.
        type(liric_session_t), intent(inout) :: session
        character(len=*), intent(in) :: name
        type(c_ptr), intent(in) :: ret_typ
        character(len=:), allocatable, intent(out) :: error_msg
        type(c_ptr), intent(in), optional :: param_types(:)
        character(kind=c_char), allocatable :: c_name(:)
        type(c_ptr), allocatable, target :: params(:)
        type(c_ptr) :: params_ptr
        type(lr_error_t) :: error
        integer(c_int) :: status

        declare_extern = .false.
        params_ptr = c_null_ptr
        allocate (params(0))
        if (present(param_types)) then
            params = param_types
            if (size(params) > 0) params_ptr = c_loc(params)
        end if
        call clear_liric_error(error)
        call to_c_chars(name, c_name)
        status = lr_session_declare(session%handle, c_name, ret_typ, params_ptr, &
            int(size(params), c_int32_t), c_false, error)
        if (.not. status_ok(status, error, error_msg)) return
        declare_extern = .true.
    end function declare_extern

    logical function declare_extern_ptr_arg(session, name, ret_typ, error_msg)
        ! Declare an external C function taking one pointer argument.
        type(liric_session_t), intent(inout) :: session
        character(len=*), intent(in) :: name
        type(c_ptr), intent(in) :: ret_typ
        character(len=:), allocatable, intent(out) :: error_msg

        declare_extern_ptr_arg = declare_extern(session, name, ret_typ, &
            error_msg, [lr_type_ptr_s(session%handle)])
    end function declare_extern_ptr_arg

    logical function call_extern_i64(session, name, result, error_msg)
        ! Call a no-argument external function returning i64.
        type(liric_session_t), intent(inout) :: session
        character(len=*), intent(in) :: name
        type(lr_operand_desc_t), intent(out) :: result
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: args(0)

        call_extern_i64 = call_extern(session, name, args, &
            lr_type_i64_s(session%handle), &
            0_c_int32_t, result, error_msg)
    end function call_extern_i64

    logical function call_extern(session, name, args, ret_typ, fixed_args, &
            result, error_msg)
        ! Emit a fixed-arg external-ABI call and capture its result vreg.
        type(liric_session_t), intent(inout) :: session
        character(len=*), intent(in) :: name
        type(lr_operand_desc_t), intent(in) :: args(:)
        type(c_ptr), intent(in) :: ret_typ
        integer(c_int32_t), intent(in) :: fixed_args
        type(lr_operand_desc_t), intent(out) :: result
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t), allocatable, target :: operands(:)
        type(lr_operand_desc_t) :: callee
        type(lr_inst_desc_t) :: inst
        type(lr_error_t) :: error
        character(kind=c_char), allocatable :: c_name(:)
        integer(c_int32_t) :: sym_id, vreg
        integer :: nargs

        call_extern = .false.
        call to_c_chars(name, c_name)
        sym_id = lr_session_intern(session%handle, c_name)
        if (sym_id < 0_c_int32_t) then
            error_msg = 'call_extern: could not intern '//trim(name)
            return
        end if
        callee%kind = LR_OP_KIND_GLOBAL
        callee%payload = int(sym_id, c_int64_t)
        callee%typ = lr_type_ptr_s(session%handle)
        callee%global_offset = 0_c_int64_t

        nargs = size(args)
        allocate (operands(nargs + 1))
        operands(1) = callee
        if (nargs > 0) operands(2:nargs + 1) = args

        inst%op = LR_OP_CALL
        inst%typ = ret_typ
        inst%dest = 0_c_int32_t
        inst%operands = c_loc(operands)
        inst%num_operands = int(nargs + 1, c_int32_t)
        inst%indices = c_null_ptr
        inst%num_indices = 0_c_int32_t
        inst%align = 0_c_int32_t
        inst%icmp_pred = 0_c_int
        inst%fcmp_pred = 0_c_int
        inst%call_external_abi = .true.
        inst%call_vararg = c_false
        inst%call_fixed_args = fixed_args
        call clear_liric_error(error)
        vreg = lr_session_emit(session%handle, inst, error)
        if (.not. status_ok(error%code, error, error_msg)) return
        result%kind = LR_OP_KIND_VREG
        result%payload = int(vreg, c_int64_t)
        result%typ = ret_typ
        result%global_offset = 0_c_int64_t
        call set_empty(error_msg)
        call_extern = .true.
    end function call_extern

    logical function emit_cast(session, op, src, dst_typ, result, error_msg)
        ! Emit a unary cast (SITOFP, TRUNC, ...) and capture its result.
        type(liric_session_t), intent(inout) :: session
        integer(c_int), intent(in) :: op
        type(lr_operand_desc_t), intent(in) :: src
        type(c_ptr), intent(in) :: dst_typ
        type(lr_operand_desc_t), intent(out) :: result
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t), target :: operands(1)
        type(lr_inst_desc_t) :: inst
        type(lr_error_t) :: error
        integer(c_int32_t) :: vreg

        emit_cast = .false.
        operands(1) = src
        inst%op = op
        inst%typ = dst_typ
        inst%dest = 0_c_int32_t
        inst%operands = c_loc(operands)
        inst%num_operands = 1_c_int32_t
        inst%indices = c_null_ptr
        inst%num_indices = 0_c_int32_t
        inst%align = 0_c_int32_t
        inst%icmp_pred = 0_c_int
        inst%fcmp_pred = 0_c_int
        inst%call_external_abi = c_false
        inst%call_vararg = c_false
        inst%call_fixed_args = 0_c_int32_t
        call clear_liric_error(error)
        vreg = lr_session_emit(session%handle, inst, error)
        if (.not. status_ok(error%code, error, error_msg)) return
        result%kind = LR_OP_KIND_VREG
        result%payload = int(vreg, c_int64_t)
        result%typ = dst_typ
        result%global_offset = 0_c_int64_t
        call set_empty(error_msg)
        emit_cast = .true.
    end function emit_cast

end module liric_session_timing_bindings
