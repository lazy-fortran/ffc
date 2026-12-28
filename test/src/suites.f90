module suites
    !! Runs the programs of a suite with ffc and with gfortran. The results of gfortran are kept, so only the first run is slow.
    !!
    !! RESULTS/SUITE.txt gets one line for each program: name, result, reason, with tabs between them.
    use fortstd_hash, only: sha256_string
    use fortstd_string, only: string_list_t, split, starts_with, ends_with, contains_str, to_lower
    use fortstd_system, only: file_exists, folder_remove_tree
    use fortstd_status, only: status_t
    use suite_cases, only: case_t, read_cases
    use test_tools, only: begin, finish, argument_path, argument_count, read_file, write_file, make_folder, run, run_t, for_all, number, work
    use fortstd_program, only: program_arguments
    implicit none
    private
    public :: test_suite

    character(*), parameter :: LINE_END = new_line('a'), TAB = achar(9)
    character(*), parameter :: LIMIT = 'prlimit --as=4000000000 --fsize=100000000 --core=0 '
    integer, parameter :: SECONDS = 20
    integer, parameter :: TRANSLATED = 0, REJECTED = 1       ! by gfortran

    enum, bind(c)
        enumerator :: RIGHT = 1, OUTPUT_DIFFERS, WRONG, NOT_TRANSLATED, BROKEN, ACCEPTED_INVALID, NEEDS_C, NO_JUDGE
    end enum
    character(*), parameter :: RESULT_NAMES(8) = [character(len=16) :: 'right', 'other output', 'wrong', 'rejected', 'broken', &
        'accepts invalid', 'needs C', 'no judge']

    type(case_t), allocatable :: cases(:)
    integer, allocatable :: results(:)

    type :: reason_t
        character(len=:), allocatable :: s
    end type reason_t
    type(reason_t), allocatable :: reasons(:)
    character(len=:), allocatable :: build, chain, start, kept, library, start_text

contains

    subroutine test_suite()
        character(len=:), allocatable :: suite, only
        type(string_list_t) :: arguments
        call begin()
        call program_arguments(arguments)
        build = argument_path(1)
        chain = argument_path(2)
        start = argument_path(3)
        call make_folder(arguments%get(4))
        kept = argument_path(4)
        suite = arguments%get(5)
        only = ''
        if (arguments%n > 6) only = arguments%get(7)
        call read_file(build // '/library.x86_64', library)
        call read_start()
        call read_cases(suite, argument_path(6), cases)
        kept = kept // '/' // suite
        call make_folder(kept)
        if (len(only) > 0) call keep_only(only)
        allocate (results(size(cases)), source=0)
        allocate (reasons(size(cases)))
        call for_all(size(cases), judge)
        if (len(only) == 0) call write_results()
        call show(len(only) > 0)
        call finish(suite // ': ' // number(count(results == RIGHT)) // ' of ' // number(size(cases)) // ' right')
    end subroutine test_suite

    subroutine read_start()
        character(len=:), allocatable :: part
        character(*), parameter :: FILES(4) = [character(len=42) :: 'program_start.a2', 'fortran/library/memory.a2', &
            'fortran/library/system_call_x86_64.a2', 'fortran/library/float_state_x86_64.a2']
        integer :: i
        start_text = ''
        do i = 1, size(FILES)
            call read_file(start // '/' // trim(FILES(i)), part)
            start_text = start_text // part
        end do
    end subroutine read_start

    subroutine keep_only(only)
        character(*), intent(in) :: only
        type(string_list_t) :: lines
        character(len=:), allocatable :: text
        logical, allocatable :: is_wanted(:)
        integer :: i, k, at
        allocate (is_wanted(size(cases)))
        do i = 1, size(cases)
            is_wanted(i) = contains_one(cases(i)%name, only)
        end do
        if (file_exists(kept // '.txt')) then
            call read_file(kept // '.txt', text)
            lines = split(text, LINE_END)
            k = 1
            do i = 1, lines%n
                if (.not. contains_one(lines%items(i)%s, only)) cycle
                at = index(lines%items(i)%s, TAB)
                do k = 1, size(cases)
                    if (cases(k)%name == lines%items(i)%s(:at - 1)) is_wanted(k) = .true.
                end do
            end do
        end if
        cases = pack(cases, is_wanted)
    end subroutine keep_only

    logical function contains_one(text, parts)
        !! One of the parts, which stand with | between them.
        character(*), intent(in) :: text, parts
        type(string_list_t) :: list
        integer :: i
        list = split(parts, '|')
        contains_one = .false.
        do i = 1, list%n
            contains_one = contains_one .or. contains_str(text, list%items(i)%s)
        end do
    end function contains_one

    recursive subroutine judge(i)
        integer, intent(in) :: i
        character(len=:), allocatable :: folder, source, expected, reason
        type(run_t) :: ours, done
        type(status_t) :: status
        integer :: compiled, expected_status, k
        logical :: is_right
        reasons(i)%s = ''
        do k = 1, cases(i)%files%n
            if (ends_with(cases(i)%files%items(k)%s, '.c') .or. ends_with(cases(i)%files%items(k)%s, '.cpp')) then
                results(i) = NEEDS_C
                return
            end if
        end do
        folder = work // '/' // number(i)
        call make_folder(folder)
        call read_source(cases(i), folder, source)
        call ask_gfortran(cases(i), folder, source, compiled, expected_status, expected)
        ours = run(build // '/host-fortran_to_a2', source // LINE_END // library, seconds=SECONDS)
        if (ours%status == 0) then
            call write_file(folder // '/text', start_text // ours%output)
            done = run('sh -c ' // chain // '/starter${IFS}' // chain // '/a2<text>a', folder=folder, seconds=SECONDS)
            if (done%status /= 0 .and. has_program(ours%output) .and. &
                (cases(i)%is_run .or. .not. starts_with(done%error, 'x_'))) then    ! a procedure that is nowhere
                results(i) = BROKEN
                reasons(i)%s = 'a2: ' // first_line(done%error)
            end if
        else if (ours%status == 1 .and. .not. contains_str(ours%error, 'runtime error')) then
            results(i) = NOT_TRANSLATED
            reasons(i)%s = without_place(first_line(ours%error))
        else
            results(i) = BROKEN
            reasons(i)%s = 'status ' // number(ours%status) // ' ' // first_line(ours%error)
        end if
        if (compiled == REJECTED .and. .not. cases(i)%is_judged_by_itself) then
            if (results(i) == NOT_TRANSLATED) then
                results(i) = RIGHT
                reasons(i)%s = 'invalid'
            else if (results(i) == 0) then
                results(i) = ACCEPTED_INVALID
                reasons(i)%s = expected
            end if
        else if (results(i) == 0) then
            results(i) = RIGHT
            if (cases(i)%is_run) then
                done = run(LIMIT // chain // '/starter ' // folder // '/a', folder=folder, seconds=SECONDS)
                if (compiled == REJECTED) then
                    is_right = (done%status /= 0) .eqv. cases(i)%may_fail
                    expected = done%output
                    expected_status = merge(1, 0, cases(i)%may_fail)
                else
                    is_right = done%status == expected_status .or. (cases(i)%may_fail .and. done%status /= 0 .and. expected_status /= 0)
                    if (any(expected_status == [124, 134, 136, 139]) .and. .not. cases(i)%may_fail) then
                        results(i) = NO_JUDGE
                        reasons(i)%s = 'gfortran: status ' // number(expected_status)
                    end if
                end if
                if (cases(i)%is_judged_by_itself .and. .not. cases(i)%may_fail .and. done%status == 0 .and. .not. is_right) then
                    results(i) = RIGHT                 ! the program checks its results and gfortran fails
                    expected = done%output
                    is_right = .true.
                end if
                if (results(i) == NO_JUDGE) then
                    continue
                else if (.not. is_right) then
                    results(i) = WRONG
                    call difference(done%output, expected, reason)
                    reasons(i)%s = 'status ' // number(done%status) // ' instead of ' // number(expected_status) // ' ' // &
                        first_line(done%error(last_start(done%error):)) // ' ' // reason
                else if (done%output /= expected) then
                    results(i) = OUTPUT_DIFFERS
                    call difference(done%output, expected, reason)
                    reasons(i)%s = reason
                end if
            end if
        end if
        call folder_remove_tree(folder, status)
    end subroutine judge

    pure logical function has_program(text)
        character(*), intent(in) :: text
        has_program = index(text, LINE_END // ':start' // LINE_END) > 0 .or. starts_with(text, ':start' // LINE_END)
    end function has_program

    recursive subroutine read_source(this, folder, source)
        !! All files of a program behind each other, with their included files, and in front a line with language and form.
        type(case_t), intent(in) :: this
        character(*), intent(in) :: folder
        character(len=:), allocatable, intent(out) :: source
        character(len=:), allocatable :: name, text, options, path
        logical :: is_fixed, is_free
        type(run_t) :: done
        integer :: i
        source = ''
        call join_options(this, options)
        is_fixed = contains_str(options, ' -ffixed-form ')
        is_free = contains_str(options, ' -ffree-form ')
        if (allocated(this%text)) source = this%text
        do i = 1, this%files%n
            name = this%files%items(i)%s
            path = this%folder // '/' // name
            if (.not. file_exists(path)) cycle
            if (i == this%files%n .and. .not. is_free) is_fixed = is_fixed .or. ends_with(to_lower(name), '.f') .or. &
                ends_with(to_lower(name), '.for')
            if (contains_str(name, '.F') .or. contains_str(options, ' -cpp ')) then
                done = run('gfortran -cpp -E -P ' // options // path, folder=this%folder)
                text = done%output
            else
                call read_file(path, text)
            end if
            call include_files(text, this%folder, 1)
            source = source // text // LINE_END
        end do
        text = '!$fo language(' // trim(language_of(options, to_lower(source))) // ')'
        if (is_fixed) text = text // ' form(fixed)'
        if (contains_str(options, ' -fbackslash ')) text = text // ' escapes(backslash)'
        source = text // LINE_END // source
        associate (unused => folder)
        end associate
    end subroutine read_source

    pure function language_of(options, source) result(language)
        character(*), intent(in) :: options, source
        character(len=8) :: language
        language = 'gnu'
        if (contains(options, '-std=f95')) language = '1995'
        if (contains(options, '-std=f2003')) language = '2003'
        if (contains(options, '-std=f2008')) language = '2008'
        if (contains(options, '-std=f2018')) language = '2018'
        if (contains(options, '-std=f2023')) language = '2023'
        if (contains(source, 'end template') .or. contains(source, 'template function') .or. &
            contains(source, 'template subroutine') .or. contains(source, 'end requirement')) language = 'lfortran'
    end function language_of

    pure logical function contains(text, part)
        character(*), intent(in) :: text, part
        contains = index(text, part) > 0
    end function contains

    recursive subroutine include_files(text, folder, depth)
        character(len=:), allocatable, intent(inout) :: text
        character(*), intent(in) :: folder
        integer, intent(in) :: depth
        character(len=:), allocatable :: whole, line, name, part
        integer :: first, last, from, to
        if (depth > 10) return
        if (.not. contains_str(to_lower(text), 'include')) return
        whole = ''
        first = 1
        do while (first <= len(text))
            last = index(text(first:), LINE_END)
            last = merge(len(text) + 1, first + last - 1, last == 0)
            line = trim(adjustl(text(first:last - 1)))
            part = line // LINE_END
            if (starts_with(to_lower(line), 'include')) then
                from = scan(line, '''"')
                to = scan(line, '''"', back=.true.)
                if (from > 0 .and. to > from) then
                    name = folder // '/' // line(from + 1:to - 1)
                    if (len_trim(line(8:from - 1)) == 0 .and. file_exists(name)) then
                        call read_file(name, part)
                        call include_files(part, folder, depth + 1)
                        whole = whole // part // LINE_END
                        first = last + 1
                        cycle
                    end if
                end if
            end if
            whole = whole // text(first:last - 1) // LINE_END
            first = last + 1
        end do
        text = whole
    end subroutine include_files

    recursive subroutine ask_gfortran(this, folder, source, compiled, status, output)
        !! `output` is what the program prints, or the first message of the compiler.
        type(case_t), intent(in) :: this
        character(*), intent(in) :: folder, source
        integer, intent(out) :: compiled, status
        character(len=:), allocatable, intent(out) :: output
        character(len=:), allocatable :: path, options, files, text, own
        character(len=16) :: key
        type(run_t) :: done
        integer :: i, at, attempt
        call join_options(this, options)
        options = '-w' // options
        key = sha256_string(this%name // options // merge('r', 'c', this%is_run) // source)
        path = kept // '/' // key
        if (file_exists(path)) then
            call read_file(path, text)
            read (text(:index(text, LINE_END) - 1), *) compiled, status
            output = text(index(text, LINE_END) + 1:)
            return
        end if
        own = folder // '/gfortran'
        call make_folder(own)
        do attempt = 1, 2
            files = ''
            if (allocated(this%text)) then
                call write_file(own // '/a.f90', this%text)
                files = ' a.f90'
            end if
            do i = 1, this%files%n
                associate (name => this%files%items(merge(i, this%files%n + 1 - i, attempt == 1))%s)
                    if (file_exists(this%folder // '/' // name)) files = files // ' ' // this%folder // '/' // name
                end associate
            end do
            if (this%is_run) then
                done = run('gfortran ' // options // ' -o a' // files, folder=own, seconds=120)
            else
                done = run('gfortran ' // options // ' -c' // files, folder=own, seconds=120)
            end if
            if (done%status == 0 .or. this%files%n < 2) exit
        end do
        compiled = merge(TRANSLATED, REJECTED, done%status == 0)
        status = 0
        if (compiled == REJECTED) then
            at = index(done%error, 'Error: ')
            if (at == 0) at = 1
            output = first_line(done%error(at:))
        else
            output = ''
            if (this%is_run) then
                done = run(LIMIT // own // '/a', folder=own, seconds=SECONDS)
                status = done%status
                output = done%output
            end if
        end if
        call write_file(path, number(compiled) // ' ' // number(status) // LINE_END // output)
    end subroutine ask_gfortran

    pure subroutine join_options(this, text)
        type(case_t), intent(in) :: this
        character(len=:), allocatable, intent(out) :: text
        integer :: i
        text = ' '
        do i = 1, this%options%n
            text = text // this%options%items(i)%s // ' '
        end do
    end subroutine join_options

    ! texts for people

    pure function first_line(text) result(line)
        character(*), intent(in) :: text
        character(len=min(index(text // LINE_END, LINE_END) - 1, 150)) :: line
        line = text
    end function first_line

    pure integer function last_start(text)
        !! Where the last line begins.
        character(*), intent(in) :: text
        last_start = index(text(:max(0, len(text) - 1)), LINE_END, back=.true.) + 1
    end function last_start

    pure function without_place(message) result(text)
        !! Without `line N: ` in front.
        character(*), intent(in) :: message
        character(len=len(message) - merge(index(message, ': ') + 1, 0, starts_with(message, 'line '))) :: text
        text = message(len(message) - len(text) + 1:)
    end function without_place

    recursive subroutine difference(got, expected, text)
        !! The first line that differs.
        character(*), intent(in) :: got, expected
        character(len=:), allocatable, intent(out) :: text
        integer :: a, b, a_end, b_end, line
        text = ''
        if (got == expected .and. len(got) == len(expected)) return
        a = 1
        b = 1
        line = 0
        do
            line = line + 1
            a_end = a + index(got(a:) // LINE_END, LINE_END) - 1
            b_end = b + index(expected(b:) // LINE_END, LINE_END) - 1
            if (got(a:a_end - 1) /= expected(b:b_end - 1) .or. a_end - a /= b_end - b) exit
            a = a_end + 1
            b = b_end + 1
            if (a > len(got) .or. b > len(expected)) then
                a_end = min(max(a, a_end), len(got) + 1)
                exit
            end if
        end do
        text = 'line ' // number(line) // ': "' // got(a:min(a + 100, a_end - 1)) // '" instead of "' // &
            expected(b:min(b + 100, b_end - 1)) // '"'
    end subroutine difference

    subroutine write_results()
        character(len=:), allocatable :: text
        integer :: i
        text = ''
        do i = 1, size(cases)
            text = text // cases(i)%name // TAB // trim(RESULT_NAMES(results(i))) // TAB // reasons(i)%s // LINE_END
        end do
        call write_file(kept // '.txt', text)
    end subroutine write_results

    subroutine show(with_all)
        logical, intent(in) :: with_all
        integer :: i, k
        do i = 1, size(RESULT_NAMES)
            k = count(results == i)
            if (k > 0) print '(a16, i6, f7.1, a)', RESULT_NAMES(i), k, 100.0*k/size(cases), ' %'
        end do
        if (.not. with_all) return
        do i = 1, size(cases)
            if (results(i) /= RIGHT) print '(5a)', cases(i)%name, TAB, trim(RESULT_NAMES(results(i))), TAB, reasons(i)%s
        end do
    end subroutine show

end module suites
