program ffc_main
    use, intrinsic :: iso_fortran_env, only: error_unit
    use ffc_module_artefact, only: FFC_FMOD_VERSION
    use fortfront_compiler, only: compiler_frontend_options_t, &
        compiler_frontend_result_t, &
        compile_frontend_from_file, compile_frontend_from_string, &
        INPUT_MODE_LAZY, &
        INPUT_MODE_STANDARD
    use session_program_lowering, only: lower_program_to_liric_exe, &
        lower_program_to_liric_object, link_objects_to_liric_exe
    use ffc_cli_options, only: cli_options_t, parse_arguments, CLI_PATH_LEN
    use ffc_include_expansion, only: expand_source_includes
    use ffc_safety, only: run_safety_check
    implicit none

    type(compiler_frontend_options_t) :: frontend_options
    type(compiler_frontend_result_t) :: frontend_result
    type(cli_options_t) :: opts
    character(len=CLI_PATH_LEN), allocatable :: argv(:)
    character(len=:), allocatable :: error_msg
    character(len=:), allocatable :: diag_msg
    character(len=:), allocatable :: primary_diag
    character(len=CLI_PATH_LEN) :: output_file
    character(len=CLI_PATH_LEN), allocatable :: search_paths(:)
    character(len=:), allocatable :: program_source
    character(len=:), allocatable :: include_error
    integer :: nargs, i, arg_len

    nargs = command_argument_count()
    if (nargs < 1) then
        call print_usage()
        stop 1, quiet=.true.
    end if

    allocate (argv(nargs))
    do i = 1, nargs
        call get_command_argument(i, argv(i), length=arg_len)
        if (arg_len >= CLI_PATH_LEN) &
            call report_failure('command-line path too long (>= 512 chars)')
        call get_command_argument(i, argv(i))
    end do
    call parse_arguments(argv, opts)
    if (opts%show_version) then
        print '(A)', 'ffc '//FFC_FMOD_VERSION
        stop 0
    end if
    if (opts%show_help) then
        call print_usage()
        stop 0
    end if
    if (opts%error) then
        call report_failure(opts%error_message)
    end if

    output_file = opts%output_file
    if (len_trim(output_file) == 0) output_file = default_output_name(opts%emit_object)

    if (len_trim(opts%input_file) == 0) then
        call link_objects_to_liric_exe(trim(output_file), opts%link_inputs, &
            error_msg)
        if (len_trim(error_msg) > 0) call report_failure(error_msg)
        stop 0, quiet=.true.
    end if

    ! A .fmod sits beside the .o it was emitted with, so a linked object's
    ! directory is also searched when resolving `use`.
    search_paths = opts%include_paths
    do i = 1, size(opts%link_inputs)
        call append_path(search_paths, dirname(trim(opts%link_inputs(i))))
    end do

    ! INCLUDE lines are expanded textually before the frontend sees the source,
    ! so included declarations take part in semantic analysis in place. When the
    ! input file itself cannot be read, program_source stays unallocated and the
    ! frontend's own file diagnostic is used instead.
    call expand_source_includes(trim(opts%input_file), opts%include_paths, &
        program_source, include_error)
    if (len_trim(include_error) > 0) call report_failure(include_error)

    ! A .lf file is lazy Fortran by definition: compile it under lazy inference,
    ! which standardizes the AST so inferred declarations (including function
    ! result variables) gain explicit types before lowering. Routing by
    ! extension is robust: it does not depend on standard-mode semantics
    ! rejecting the bare lazy fragment to trigger a retry.
    !
    ! For standard sources, lower from the declared AST first. This preserves the
    ! diagnostics for genuinely unsupported constructs and compiles every
    ! declared program. An undeclared-variable failure is retried under lazy
    ! inference only for a bare statement fragment without any program unit, or
    ! when FortFront accepted the program and ffc's lowering lacks the implicit
    ! typing it needs. A program FortFront diagnoses, such as an undeclared name
    ! under IMPLICIT NONE, is invalid and keeps its diagnostic. The standard
    ! diagnostic is reported on total failure, never the lazy retry's.
    if (opts%safety .and. allocated(program_source)) call check_safety()

    if (opts%infer .or. is_lazy_source(opts%input_file)) then
        if (.not. try_compile(INPUT_MODE_LAZY, .true.)) &
            call report_failure(diag_msg)
    else if (.not. try_compile(INPUT_MODE_STANDARD, .false.)) then
        primary_diag = diag_msg
        if (needs_inference(primary_diag) .and. &
            (.not. frontend_result%has_program_unit() .or. &
             frontend_result%success())) then
            if (.not. try_compile(INPUT_MODE_LAZY, .true.)) &
                call report_failure(primary_diag)
        else
            call report_failure(primary_diag)
        end if
    end if

contains

    subroutine check_safety()
        !! Safety findings go to stderr; a definite one stops the compile.
        character(len=:), allocatable :: report
        logical :: definite

        call run_safety_check(trim(opts%input_file), program_source, search_paths, &
            trim(output_file), report, definite)
        if (len(report) > 0) write (error_unit, '(a)', advance='no') report
        if (definite) stop 1, quiet=.true.
    end subroutine check_safety

    ! Compile and lower under one dialect config. Returns .true. on success.
    ! On failure leaves diag_msg set to the frontend or lowering error.
    logical function try_compile(input_mode, standardize) result(ok)
        integer, intent(in) :: input_mode
        logical, intent(in) :: standardize

        ok = .false.
        frontend_options = compiler_frontend_options_t()
        frontend_options%run_semantics = .true.
        frontend_options%input_mode = input_mode
        frontend_options%standardize = standardize

        if (allocated(program_source)) then
            call compile_frontend_from_string(program_source, frontend_result, &
                frontend_options)
        else
            call compile_frontend_from_file(trim(opts%input_file), &
                frontend_result, frontend_options)
        end if
        if (.not. frontend_result%success()) then
            diag_msg = trim(frontend_result%diagnostic_text)
            if (.not. derived_type_accessibility_only(diag_msg)) return
        end if

        error_msg = ''
        if (opts%emit_object) then
            call lower_program_to_liric_object(frontend_result%arena, &
                frontend_result%root_index, &
                trim(output_file), error_msg, &
                search_paths, backend=opts%backend, opt_level=opts%opt_level, &
                lazy_mode=input_mode == INPUT_MODE_LAZY)
        else
            call lower_program_to_liric_exe(frontend_result%arena, &
                frontend_result%root_index, &
                trim(output_file), error_msg, &
                search_paths, opts%link_inputs, backend=opts%backend, &
                opt_level=opts%opt_level, &
                lazy_mode=input_mode == INPUT_MODE_LAZY)
        end if
        if (len_trim(error_msg) > 0) then
            ! A procedure-only source is a valid compile-only translation unit.
            ! gfortran treats it as compile-only only with an explicit -c; any
            ! other invocation is a link and gfortran answers with a collect2
            ! failure, nonzero exit, and no file.  ffc keeps one documented
            ! superset (docs/SUPPORT_CONTRACT.md, Procedure-only units): an
            ! output name carrying an object suffix (.o/.obj, any case) is also
            ! accepted as object emission.  Every other output name must exit
            ! nonzero without writing, so a valid exe request never silently
            ! produces a relocatable file.
            if (.not. opts%emit_object .and. procedure_only_object_diagnostic( &
                error_msg) .and. output_suffix_is_object(output_file)) then
                call lower_program_to_liric_object(frontend_result%arena, &
                    frontend_result%root_index, trim(output_file), error_msg, &
                    search_paths, backend=opts%backend, opt_level=opts%opt_level, &
                    lazy_mode=input_mode == INPUT_MODE_LAZY)
            end if
        end if
        if (len_trim(error_msg) > 0) then
            diag_msg = trim(error_msg)
            return
        end if
        ok = .true.
    end function try_compile

    logical function output_suffix_is_object(name) result(is_object)
        character(len=*), intent(in) :: name
        character(len=:), allocatable :: lowered
        integer :: dot

        is_object = .false.
        lowered = to_lower(trim(name))
        dot = scan(lowered, ".", back = .true.)
        if (dot < 1) return
        is_object = lowered(dot:) == ".o" .or. lowered(dot:) == ".obj"
    end function output_suffix_is_object

    function to_lower(text) result(out)
        character(len=*), intent(in) :: text
        character(len=len(text)) :: out
        integer :: i, ic

        out = text
        do i = 1, len_trim(out)
            ic = iachar(out(i:i))
            if (ic >= iachar('A') .and. ic <= iachar('Z')) &
                out(i:i) = achar(ic + 32)
        end do
    end function to_lower

    logical function procedure_only_object_diagnostic(message) result(matches)
        character(len=*), intent(in) :: message

        matches = index(trim(message), &
            'no main program unit: a procedure-only translation unit') == 1
    end function procedure_only_object_diagnostic

    logical function derived_type_accessibility_only(message) result(allowed)
        character(len=*), intent(in) :: message

        allowed = index(message, "Derived type '") > 0 .and. &
            index(message, "' is not accessible in this scope") > 0
    end function derived_type_accessibility_only

    subroutine report_failure(message)
        character(len=*), intent(in) :: message
        character(len=:), allocatable :: text
        character(len=:), allocatable :: file
        integer :: line
        integer :: column

        call split_diagnostic(message, line, column, text)
        file = trim(opts%input_file)
        if (len_trim(file) == 0) file = 'ffc'

        if (opts%json_diagnostics) then
            write (error_unit, '(A)') '[{"file":"'//json_escape(file)// &
                '","line":'//int_text(line)//',"column":'// &
                int_text(column)//',"severity":"error","message":"'// &
                json_escape(text)//'"}]'
        else
            write (error_unit, '(A)') trim(file)//':'//int_text(line)// &
                ':'//int_text(column)//': error: '//trim(text)
        end if
        stop 1, quiet=.true.
    end subroutine report_failure

    subroutine split_diagnostic(message, line, column, text)
        character(len=*), intent(in) :: message
        integer, intent(out) :: line
        integer, intent(out) :: column
        character(len=:), allocatable, intent(out) :: text
        character(len=*), parameter :: LINE_MARKER = ' at line '
        character(len=*), parameter :: COLUMN_MARKER = ', column '
        integer :: line_pos
        integer :: column_pos
        integer :: after_column
        integer :: colon_pos
        integer :: io_stat

        line = 1
        column = 1
        text = trim(message)
        line_pos = index(text, LINE_MARKER)
        if (line_pos == 0) return
        column_pos = index(text, COLUMN_MARKER)
        if (column_pos <= line_pos) return
        read (text(line_pos + len(LINE_MARKER):column_pos - 1), *, &
            iostat=io_stat) line
        if (io_stat /= 0) then
            line = 1
            return
        end if
        after_column = column_pos + len(COLUMN_MARKER)
        colon_pos = index(text(after_column:), ':')
        if (colon_pos == 0) return
        read (text(after_column:after_column + colon_pos - 2), *, &
            iostat=io_stat) column
        if (io_stat /= 0) then
            column = 1
            return
        end if
        if (after_column + colon_pos <= len(text)) then
            text = trim(text(:line_pos - 1))//': '// &
                adjustl(text(after_column + colon_pos:))
        else
            text = trim(text(:line_pos - 1))
        end if
    end subroutine split_diagnostic

    function int_text(value) result(text)
        integer, intent(in) :: value
        character(len=:), allocatable :: text
        character(len=32) :: buffer

        write (buffer, '(I0)') value
        text = trim(buffer)
    end function int_text

    function json_escape(value) result(text)
        character(len=*), intent(in) :: value
        character(len=:), allocatable :: text
        integer :: i
        character(len=1) :: ch

        text = ''
        do i = 1, len_trim(value)
            ch = value(i:i)
            select case (ch)
            case ('"')
                text = text//'\"'
            case ('\')
                text = text//'\\'
            case (new_line('a'))
                text = text//'\n'
            case (achar(9))
                text = text//'\t'
            case (achar(13))
                text = text//'\r'
            case default
                if (iachar(ch) < 32) then
                    text = text//' '
                else
                    text = text//ch
                end if
            end select
        end do
    end function json_escape

    ! True when a standard-mode failure is an undeclared-variable signal, i.e.
    ! the source is a lazy fragment whose variables fortfront can infer. Genuine
    ! unsupported-construct diagnostics do not match, so they are never masked by
    ! the lazy retry.
    logical function needs_inference(diag) result(infer)
        character(len=*), intent(in) :: diag

        infer = index(diag, 'not declared') > 0 .or. &
            index(diag, 'not been declared') > 0 .or. &
            index(diag, 'implicit none') > 0
    end function needs_inference

    logical function is_lazy_source(path) result(lazy)
        ! A .lf file is lazy Fortran and must be standardized via lazy inference.
        character(len=*), intent(in) :: path
        integer :: n

        n = len_trim(path)
        lazy = n >= 3
        if (lazy) lazy = path(n - 2:n) == '.lf'
    end function is_lazy_source

    subroutine print_usage()
        print '(A)', 'Usage: ffc <input.f90> [options]'
        print '(A)', '       ffc <file>.o... -o <program>'
        print '(A)', 'Options:'
        print '(A)', '  -o <file>     Output file'
        print '(A)', '  -c            Emit object file'
        print '(A)', '  -I <dir>      Add module/include search directory'
        print '(A)', '  <file>.o      Link input object (its directory is '// &
            'searched for .fmod)'
        print '(A)', '  --backend <b> Codegen backend: isel|llvm'
        print '(A)', '  --infer       Compile as Lazy Fortran with type inference'
        print '(A)', '  --safety      FortFront safety checks with module summaries (.fsum)'
        print '(A)', '  --json        Emit diagnostics as JSON'
        print '(A)', '  --version     Print version and exit'
        print '(A)', '  --help, -h    Print this help and exit'
    end subroutine print_usage

    function default_output_name(emit_object) result(name)
        logical, intent(in) :: emit_object
        character(len=CLI_PATH_LEN) :: name

        if (emit_object) then
            name = 'a.o'
        else
            name = 'a.out'
        end if
    end function default_output_name

    function dirname(path) result(dir)
        character(len=*), intent(in) :: path
        character(len=:), allocatable :: dir
        integer :: slash

        slash = index(path, '/', back=.true.)
        if (slash > 0) then
            dir = path(1:slash - 1)
        else
            dir = '.'
        end if
    end function dirname

    subroutine append_path(paths, dir)
        character(len=CLI_PATH_LEN), allocatable, intent(inout) :: paths(:)
        character(len=*), intent(in) :: dir
        character(len=CLI_PATH_LEN), allocatable :: tmp(:)
        integer :: m

        if (.not. allocated(paths)) allocate (paths(0))
        m = size(paths)
        allocate (tmp(m + 1))
        if (m > 0) tmp(1:m) = paths(1:m)
        tmp(m + 1) = dir
        call move_alloc(tmp, paths)
    end subroutine append_path

end program ffc_main
