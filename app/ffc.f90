! The command ffc. It takes the options of gfortran, so CMake, fpm, make and configure can use it in its place.
!
!   ffc -c a.f90       translates the file with the modules it uses and writes a.o and the interfaces NAME.mod of its modules
!   ffc a.o b.f90 -lx  links by cc
!
! An object file also carries the source.
program ffc
  use, intrinsic :: iso_fortran_env, only: output_unit, error_unit
  use driver_files, only: text, append, has, read_file, write_file, file_exists, folder_of, base_of, ending_of, quoted, run, &
                          stop_with, stop_at, next_line, number_text, lower
  use driver_system, only: own_folder, make_folder, remove_file, set_environment, start, become
  use driver_objects, only: sources_in
  use library_parts, only: choose_library
  use whole_program, only: add_units, add_unit, write_program, own_modules
  use object_writer, only: assemble, choose_target
  use preprocessor, only: is_loose
  use driver_sources, only: source_options, read_source, preprocess, is_fortran_name, directives_of
  use mistake_list, only: list_mistakes
  implicit none
  ! For programs that call the library of GCC by its names, as -fopenmp of gcc gives it on Linux
  character(len=*), parameter :: gomp_of_macos = '/opt/homebrew/lib/gcc/current/libgomp.a'
  character(len=*), parameter :: end_of_line = new_line('a')
  type(text), allocatable :: arguments(:), inputs(:), folders(:), library_folders(:), for_linker(:)
  type(text), allocatable :: used_folders(:)        ! where the modules of this file were found
  type(text), allocatable :: noted_folders(:)       ! where the modules of the modules were found, for commands without their -I
  type(source_options) :: options
  character(len=:), allocatable :: home, output, module_folder, compiler, modules, linker, system_target
  character(len=:), allocatable :: machine          ! of the programs, see object_writer.f90
  logical :: only_compile, only_preprocess, only_check, is_shared
  logical :: has_warnings = .false., are_errors = .false.
  logical :: is_silent = .false., lists_unproven = .false.
  integer :: i

  home = own_folder()
  call find_machine()
  call clean_path()
  call find_linker()
  call read_environment('FFC_MODULES', modules)      ! libraries of others compiled by ffc: NAME.mod and library.a
  if (modules == '') modules = home//'/modules'
  call read_environment('FFC_TOOLS', compiler)       ! host- for the programs built by gfortran
  allocate (used_folders(0), noted_folders(0))
  allocate (arguments(0), inputs(0), folders(0), library_folders(0), for_linker(0), options%defines(0), options%includes(0))
  output = ''
  module_folder = ''
  system_target = 'linux'
  only_compile = .false.
  only_preprocess = .false.
  only_check = .false.
  is_shared = .false.
  call read_arguments()
  call read_environment('TMPDIR', options%work)
  if (options%work == '') options%work = '/tmp'
  options%work = make_folder(options%work//'/ffc.')
  if (options%work == '') call stop_with('cannot make a folder for passing files')
  if (linker /= '') then
    call read_link_options()
    call link()
    stop
  end if
  linker = 'cc'
  call read_options()
  if (size(inputs) == 0) call stop_with('no input files')
  if (only_preprocess) then
    call show_preprocessed()
  else if (only_compile .or. only_check) then
    if (output /= '' .and. size(inputs) > 1) call stop_with('-o names one file, but there are more')
    do i = 1, size(inputs)
      call compile(inputs(i)%s)
    end do
  else
    call link()
  end if

contains

  subroutine find_machine()                          ! make_command writes it
    integer :: at, first, last
    logical :: is_there
    call read_file(home//'/target', machine, is_there)
    if (.not. is_there) machine = 'x86_64-linux'
    at = 1
    call next_line(machine, at, first, last)
    machine = machine(first:last)
    call choose_target(machine)
    options%processor_words = ''
    if (index(machine, 'aarch64') == 1) options%processor_words = ' processor(aarch64) lacks(real10)'
    if (machine == 'aarch64-macos') options%processor_words = options%processor_words//' system(macos)'
  end subroutine find_machine

  subroutine read_environment(name, value)
    character(len=*), intent(in) :: name
    character(len=:), allocatable, intent(out) :: value
    integer :: length
    call get_environment_variable(name, length=length)
    allocate (character(len=length) :: value)
    if (length > 0) call get_environment_variable(name, value)
  end subroutine read_environment

  subroutine clean_path()                            ! cc, gcc and so on are now those behind the folder of the command
    character(len=:), allocatable :: path, rest, folder, cleaned
    integer :: at
    call read_environment('PATH', path)
    rest = path//':'
    cleaned = ''
    do while (rest /= '')
      at = index(rest, ':')
      folder = rest(:at - 1)
      rest = rest(at + 1:)
      if (folder == '' .or. folder == home//'/bin' .or. folder == home//'/bin/') cycle
      cleaned = cleaned//':'//folder
    end do
    if (len(cleaned) > 0) call set_environment('PATH', cleaned(2:))
  end subroutine clean_path

  ! Under the name of a C or C++ compiler the command only links object files, and leaves everything else to that compiler
  subroutine find_linker()
    character(len=:), allocatable :: a
    type(text), allocatable :: command(:)
    integer :: i, length
    logical :: links
    call get_command_argument(0, length=length)
    allocate (character(len=length) :: a)
    call get_command_argument(0, a)
    linker = base_of(a)
    if (linker /= 'cc' .and. linker /= 'gcc' .and. linker /= 'c++' .and. linker /= 'g++') then
      linker = ''
      return
    end if
    links = .false.
    call append(command, linker)
    do i = 1, command_argument_count()
      deallocate (a)
      call get_command_argument(i, length=length)
      allocate (character(len=length) :: a)
      call get_command_argument(i, a)
      call append(command, a)
      if (a == '') cycle
      if (a(1:1) == '@') links = .true.
      select case (a)
      case ('-c', '-S', '-E', '-M', '-MM', '-fsyntax-only', '-r')
        links = .false.
        exit
      end select
      select case (ending_of(a))
      case ('c', 'cc', 'cpp', 'cxx', 'C')
        links = .false.
        exit
      case ('o', 'a', 'so')
        links = .true.
      end select
    end do
    if (links) return
    do i = i + 1, command_argument_count()
      deallocate (a)
      call get_command_argument(i, length=length)
      allocate (character(len=length) :: a)
      call get_command_argument(i, a)
      call append(command, a)
    end do
    call become(command)
    call stop_with('there is no '//linker)
  end subroutine find_linker

  ! ------ Options

  subroutine read_arguments()                        ! @file stands for the arguments in it
    character(len=:), allocatable :: a, content
    integer :: i, length
    logical :: is_there
    do i = 1, command_argument_count()
      call get_command_argument(i, length=length)
      if (allocated(a)) deallocate (a)
      allocate (character(len=length) :: a)
      if (length > 0) call get_command_argument(i, a)
      if (length > 1 .and. a(1:min(1, length)) == '@') then
        call read_file(a(2:), content, is_there)
        if (is_there) then
          call divide(content)
          cycle
        end if
      end if
      call append(arguments, a)
    end do
  end subroutine read_arguments

  subroutine divide(content)                         ! at spaces, with quotes and backslashes as in the shell
    character(len=*), intent(in) :: content
    character(len=:), allocatable :: word
    character(len=1) :: c, mark
    integer :: i
    logical :: is_word
    word = ''
    mark = ' '
    is_word = .false.
    i = 1
    do while (i <= len(content))
      c = content(i:i)
      if (mark /= ' ' .and. c == mark) then
        mark = ' '
      else if (c == '\' .and. mark /= '''' .and. i < len(content)) then
        i = i + 1
        word = word//content(i:i)
        is_word = .true.
      else if (mark == ' ' .and. (c == '''' .or. c == '"')) then
        mark = c
        is_word = .true.
      else if (mark == ' ' .and. (c == ' ' .or. iachar(c) < 32)) then
        if (is_word) call append(arguments, word)
        word = ''
        is_word = .false.
      else
        word = word//c
        is_word = .true.
      end if
      i = i + 1
    end do
    if (is_word) call append(arguments, word)
  end subroutine divide

  subroutine read_link_options()                     ! of the C or C++ compiler, which gets what is not meant for ffc
    character(len=:), allocatable :: a
    integer :: i
    i = 0
    do while (i < size(arguments))
      i = i + 1
      a = arguments(i)%s
      if (a == '-shared') is_shared = .true.
      if (index(a, '-L') == 1 .and. len(a) > 2) call append(library_folders, a(3:))
      if (a == '-o' .and. i < size(arguments)) then
        i = i + 1
        output = arguments(i)%s
      else if (a /= '') then
        call append(for_linker, a)
      end if
    end do
  end subroutine read_link_options

  subroutine read_options()
    character(len=:), allocatable :: a, value, language, most_elements
    integer :: i, status
    language = ''
    most_elements = '65535'
    i = 0
    do while (i < size(arguments))
      i = i + 1
      a = arguments(i)%s
      if (len(a) < 2 .or. a(1:min(1, len(a))) /= '-') then
        if (a /= '') call append(inputs, a)
        if (a /= '') call append(for_linker, a)
        cycle
      end if
      if (is_undone(i)) cycle
      select case (a)
      case ('--version')
        write (output_unit, '(a)') 'GNU Fortran (ffc, a compiler with the options of gfortran) 16.1.0'
        stop
      case ('-dumpversion', '-dumpfullversion')
        write (output_unit, '(a)') '16.1.0'
        stop
      case ('-dumpmachine')
        select case (machine)
        case ('x86_64-linux')
          write (output_unit, '(a)') 'x86_64-pc-linux-gnu'
        case ('aarch64-linux')
          write (output_unit, '(a)') 'aarch64-unknown-linux-gnu'
        case default
          write (output_unit, '(a)') 'aarch64-apple-darwin'
        end select
        stop
      case ('-v', '-###')
        write (error_unit, '(a)') 'ffc version 16.1.0'
        if (size(arguments) == 1) stop
      case ('--system')
        i = i + 1
        if (i > size(arguments)) call stop_with('nothing behind --system')
        system_target = lower(arguments(i)%s)
      case ('--system=fortos')
        system_target = 'fortos'
      case ('--system=linux')
        system_target = 'linux'
      case ('-c', '-S')
        only_compile = .true.
      case ('-E')
        only_preprocess = .true.
      case ('-fsyntax-only')
        only_check = .true.
      case ('-Wall', '-Wextra', '-Wuninitialized', '-Wmaybe-uninitialized')
        has_warnings = .true.
      case ('-Werror')
        are_errors = .true.
      case ('-Wstrict')
        has_warnings = .true.
        lists_unproven = .true.
      case ('-w')
        has_warnings = .false.
        is_silent = .true.
      case ('-cpp')
        options%is_preprocessed = .true.
      case ('-nocpp')
        options%is_not_preprocessed = .true.
      case ('-ffree-form')
        options%is_free = .true.
        options%is_fixed = .false.
      case ('-ffixed-form')
        options%is_fixed = .true.
        options%is_free = .false.
      case ('-ffree-line-length-none', '-Wno-line-truncation', '-Wno-all', '-Wno-error', '-Wno-error=line-truncation')
        call add_kinds('lines(any)')
      case ('-ffixed-line-length-none', '-ffixed-line-length-0')
        options%width = 0
      case ('-fd-lines-as-comments')
        if (options%debug_lines == 0) options%debug_lines = 1
      case ('-fd-lines-as-code')
        options%debug_lines = 2
      case ('-fbackslash')
        options%has_escapes = .true.
      case ('-std=f95', '-std=f2003', '-std=f2008', '-std=f2018', '-std=f2023')
        options%language = a(7:)
        if (a == '-std=f95') options%language = '1995'
      case ('-std=lfortran')
        options%language = 'lfortran'
      case ('-std=gnu', '-std=legacy')
        options%language = 'gnu'
        if (a == '-std=legacy') options%has_old_formats = .true.
        if (a == '-std=legacy') call add_kinds('arguments(any)')
      case ('-fpermissive')                          ! everything that one of the other compilers takes
        options%has_structures = .true.
        options%has_old_formats = .true.
        is_loose = .true.
        call add_kinds('extensions(all) arguments(any) boz(any) overflow(wrap) texts(numbers) lines(any) intrinsics(all)')
      case ('-fallow-argument-mismatch')
        call add_kinds('arguments(any)')
      case ('-frecursive')
        call add_kinds('calls(recursive)')
      case ('-fimplicit-none')
        call add_kinds('implicit(none)')
      case ('-fmodule-private')
        call add_kinds('names(private)')
      case ('-fallow-invalid-boz')
        call add_kinds('boz(any)')
      case ('-fall-intrinsics')
        call add_kinds('intrinsics(all)')
      case ('-fdec', '-fdec-format-defaults', '-fdec-blank-format-item')
        options%has_old_formats = .true.
        if (a == '-fdec' .and. options%debug_lines == 0) options%debug_lines = 1
        if (a == '-fdec') options%has_structures = .true.
        if (a == '-fdec') options%has_long_includes = .true.
        if (a == '-fdec') call add_kinds('texts(numbers)')
      case ('-fdec-char-conversions')
        call add_kinds('texts(numbers)')
      case ('-fdec-include')
        options%has_long_includes = .true.
      case ('-fconvert=big-endian', '-fconvert=swap')
        call add_kinds('bytes(turned)')
      case ('-fdec-structure', '-fdec-intrinsic-ints')
        options%has_structures = .true.
      case ('-mavx2', '-mno-avx2')
        options%has_avx2 = a == '-mavx2'
        if (.not. options%has_avx2) options%has_fma = .false.
      case ('-mfma', '-mno-fma')
        options%has_fma = a == '-mfma'
        if (options%has_fma) options%has_avx2 = .true.
      case ('-O3', '-Ofast')
        options%has_wide_functions = .true.
        if (a == '-Ofast') call take_fast_math(.true.)
      case ('-O', '-O0', '-O1', '-O2', '-Os', '-Og')
        options%has_wide_functions = .false.
      case ('-ffast-math', '-funsafe-math-optimizations', '-Mfprelaxed', '-fp-model=fast', '-fp-model=fast=1', '-fp-model=fast=2', &
            '-ffp-model=fast', '-ffp-model=aggressive')
        call take_fast_math(.true.)
      case ('-fno-fast-math', '-fno-unsafe-math-optimizations', '-Mnofprelaxed', '-ffp-model=precise', '-fp-model=precise')
        call take_fast_math(.false.)
      case ('-ffp-model=strict', '-fp-model=strict', '-fp-model=consistent', '-Kieee')
        call take_fast_math(.false.)
        options%keeps_products = .true.
        options%has_exact_functions = a /= '-Kieee'
      case ('-fp-model')
        i = i + 1
        if (i > size(arguments)) call stop_with('nothing behind -fp-model')
        call take_fast_math(index(arguments(i)%s, 'fast') == 1)
        options%keeps_products = arguments(i)%s == 'strict' .or. arguments(i)%s == 'consistent'
        options%has_exact_functions = options%keeps_products
      case ('-fassociative-math', '-fno-associative-math')
        options%keeps_sums = a == '-fno-associative-math'
      case ('-fprotect-parens', '-fno-protect-parens')
        options%keeps_parentheses = a == '-fprotect-parens'
      case ('-freciprocal-math', '-fno-reciprocal-math', '-fcx-limited-range', '-fno-cx-limited-range')
        options%keeps_quotients = a == '-fno-reciprocal-math' .or. a == '-fno-cx-limited-range'
      case ('-ffp-contract=off', '-Mnofma', '-no-fma')
        options%keeps_products = .true.
      case ('-ffp-contract=fast', '-ffp-contract=on', '-Mfma', '-fma')
        options%keeps_products = .false.
      case ('-fopenmp')
        options%has_openmp = .true.                  ! directives become threads
        call add_kinds('calls(recursive)')
        if (machine /= 'aarch64-macos') call append(for_linker, a)       ! for C. The clang of macOS has no OpenMP
      case ('-fopenacc')
        options%has_openacc = .true.
        call append(for_linker, a)
      case ('-fno-openacc')
        options%has_openacc = .false.
      case ('-fno-openmp')
        options%has_openmp = .false.
      case ('-fdefault-integer-8')
        call add_kinds('integers(8)')
      case ('-fdefault-real-8')
        call add_kinds('reals(8)')
        if (.not. has(arguments, '-fdefault-double-8')) call add_kinds('doubles(16)')
      case ('-fdefault-real-10', '-fdefault-real-16')
        call add_kinds('reals('//a(16:)//')')
        if (.not. has(arguments, '-fdefault-double-8')) call add_kinds('doubles(16)')
      case ('-fdefault-double-8')
      case ('-freal-4-real-8', '-freal-4-real-10', '-freal-4-real-16', '-freal-8-real-4', '-freal-8-real-10', '-freal-8-real-16')
        call add_kinds('kind'//a(8:8)//'('//a(15:)//')')
      case ('-fno-range-check')
        call add_kinds('overflow(wrap)')
      case ('-fno-realloc-lhs')
        call add_kinds('shapes(kept)')
      case ('-fno-automatic')
        call add_kinds('locals(saved)')
      case ('-fno-align-commons')
        call add_kinds('commons(packed)')
      case ('-fno-sign-zero')
        call add_kinds('zeros(unsigned)')
      case ('-finit-local-zero')
        call add_kinds('unset_integers(0) unset_reals(zero) unset_logicals(false) unset_texts(0)')
      case ('-finit-derived')
        call add_kinds('unset_types(filled)')
      case ('-fbounds-check')
        call add_checks('bounds')
      case ('-finteger-4-integer-8')
        call stop_with('the option '//a//' would change the kinds of numbers, which ffc cannot do')
      case ('-shared')
        is_shared = .true.
        call append(for_linker, a)
      case ('-static', '-static-libgcc', '-static-libstdc++', '-pthread', '-rdynamic', '-pie', '-no-pie', '-s', '-nostdlib', &
            '-nodefaultlibs', '-nostartfiles')
        call append(for_linker, a)
      case ('-static-libgfortran', '-lgfortran', '-lquadmath', '-lcaf_single', '-static-libquadmath')
      case ('-Xlinker', '-T', '-u', '-z', '-framework')
        call append(for_linker, a)
        i = i + 1
        call append(for_linker, arguments(i)%s)
      case ('-MF', '-MT', '-MQ', '-idirafter', '-Xpreprocessor', '-Xassembler', '-arch', '-iquote')
        i = i + 1
      case ('-imultilib', '-MD', '-MMD', '-MP', '-M', '-MM', '-pipe', '-p', '-pg', '--coverage', '-ansi', '-pedantic')
      case default
        select case (a(1:2))
        case ('-o', '-I', '-J', '-D', '-U', '-L', '-l', '-x', '-B')
          if (len(a) > 2) then
            value = a(3:)
          else
            i = i + 1
            if (i > size(arguments)) call stop_with('nothing behind '//a)
            value = arguments(i)%s
          end if
          select case (a(1:2))
          case ('-o')
            output = value
          case ('-I')
            call append(folders, value)
          case ('-J')
            module_folder = value
          case ('-D', '-U')
            call append(options%defines, a(1:2)//value)
          case ('-L')
            call append(library_folders, value)
            call append(for_linker, '-L'//value)
          case ('-l')
            call append(for_linker, '-l'//value)
          case ('-x')
            if (index(value, 'cpp-input') > 0) options%is_preprocessed = .true.
          end select
        case default
          if (index(a, '-fcheck=') == 1) then
            call add_checks(a(9:))
          else if (index(a, '-finit-integer=') == 1) then
            call add_kinds('unset_integers('//a(16:)//')')
          else if (index(a, '-finit-character=') == 1) then
            call add_kinds('unset_texts('//a(18:)//')')
          else if (index(a, '-finit-logical=') == 1) then
            call add_kinds('unset_logicals('//lower(a(16:))//')')
          else if (index(a, '-finit-real=') == 1) then
            call add_kinds('unset_reals('//lower(a(13:))//')')
          else if (index(a, '-fmax-array-constructor=') == 1 .and. verify(a(25:), '0123456789') == 0) then
            most_elements = a(25:)
          else if (index(a, '-march=') == 1) then
            call choose_processor(a(8:))
          else if (index(a, '-Wl,') == 1) then
            call append(for_linker, a)
          else if (index(a, '-ffree-line-length-') == 1 .and. verify(a(20:), '0123456789') == 0) then
            read (a(20:), *, iostat=status) options%free_width
            call add_kinds('lines(any)')
          else if (index(a, '-ffixed-line-length-') == 1 .or. index(a, '-ffixed-line-length=') == 1) then
            read (a(21:), *, iostat=status) options%width
            if (status /= 0) call stop_with('a number is expected in '//a)
          else if (a == '-isystem' .or. a == '-include') then
            i = i + 1
            if (a == '-isystem' .and. i <= size(arguments)) call append(folders, arguments(i)%s)
          else if (index(a, '-print-') == 1) then
            call run('cc '//quoted(a), status)
            stop
          end if                                     ! others change the speed of the program, or warnings
        end select
      end select
    end do
    call add_kinds('elements('//most_elements//')')  ! of constant arrays, as gfortran
    if (index(machine, 'aarch64') == 1) options%has_fma = .true.               ! each of these processors
    if (options%has_exact_functions) options%has_wide_functions = .false.
    if (module_folder /= '') call append(options%includes, module_folder)
    do i = 1, size(folders)
      call append(options%includes, folders(i)%s)
    end do
  end subroutine read_options

  ! All of it, or nothing. An option behind it can take back a part
  subroutine take_fast_math(is_fast)
    logical, intent(in) :: is_fast
    options%keeps_sums = .not. is_fast
    options%keeps_parentheses = .not. is_fast
    options%keeps_quotients = .not. is_fast
    options%keeps_products = .false.
    options%has_exact_functions = .false.
    if (is_fast) options%has_wide_functions = .true.
  end subroutine take_fast_math

  function is_undone(place) result(answer)           ! by the opposite later in the command: -fX and -fno-X
    integer, intent(in) :: place
    logical :: answer
    character(len=:), allocatable :: opposite
    integer :: i
    answer = .false.
    if (index(arguments(place)%s, '-f') /= 1) return
    opposite = '-fno-'//arguments(place)%s(3:)
    if (index(arguments(place)%s, '-fno-') == 1) opposite = '-f'//arguments(place)%s(6:)
    do i = place + 1, size(arguments)
      if (arguments(i)%s == opposite) answer = .true.
    end do
  end function is_undone

  subroutine choose_processor(name)                  ! as gfortran names them. Those of v4 get the code for v3
    character(len=*), intent(in) :: name
    character(len=*), parameter :: old = ' x86-64 x86-64-v2 k8 k8-sse3 opteron athlon64 amdfam10 btver1 btver2 bdver1 bdver2'// &
      ' bdver3 nocona core2 nehalem corei7 westmere sandybridge corei7-avx ivybridge core-avx-i bonnell silvermont goldmont '
    character(len=*), parameter :: new = ' x86-64-v3 haswell core-avx2 broadwell skylake bdver4 znver1 znver2 znver3 znver4'// &
      ' znver5 alderlake raptorlake meteorlake arrowlake gracemont sierraforest x86-64-v4 skylake-avx512 cascadelake cooperlake'// &
      ' cannonlake icelake-client icelake-server tigerlake rocketlake sapphirerapids emeraldrapids graniterapids '
    character(len=8192) :: flags
    integer :: unit, status
    if (index(machine, 'aarch64') == 1) then         ! one code for all of them until now
      if (name /= 'native' .and. index(name, 'armv') /= 1 .and. index(name, 'apple-') /= 1) &
        call stop_with('unknown processor in -march='//name)
      return
    end if
    if (name == 'native') then
      open (newunit=unit, file='/proc/cpuinfo', status='old', action='read', iostat=status)
      if (status /= 0) return
      flags = ''
      do while (status == 0 .and. index(flags, 'flags') /= 1)
        read (unit, '(a)', iostat=status) flags
      end do
      close (unit)
      if (status /= 0) return
      options%has_avx2 = index(flags, ' avx2 ') > 0
      options%has_fma = options%has_avx2 .and. index(flags, ' fma ') > 0
    else if (index(new, ' '//name//' ') > 0) then
      options%has_avx2 = .true.
      options%has_fma = .true.
    else if (index(old, ' '//name//' ') > 0) then
      options%has_avx2 = .false.
      options%has_fma = .false.
    else
      call stop_with('unknown processor in -march='//name)
    end if
  end subroutine choose_processor

  subroutine add_kinds(kinds)
    character(len=*), intent(in) :: kinds
    if (.not. allocated(options%kinds)) options%kinds = ''
    options%kinds = options%kinds//' '//kinds
  end subroutine add_kinds

  ! bounds,do or all. The program looks for memory that it does not get in any case. bits and array-temps are ignored
  subroutine add_checks(list)
    character(len=*), intent(in) :: list
    character(len=9), parameter :: names(4) = [character(len=9) :: 'bounds', 'do', 'pointer', 'recursion']
    integer :: i
    if (index(','//list//',', ',mem,') > 0 .and. index(','//list//',', 'pointer') == 0) call add_kinds('checks(pointer)')
    do i = 1, size(names)
      if (index(','//list//',', ',no-'//trim(names(i))//',') > 0) cycle
      if (names(i) == 'recursion' .and. (has(arguments, '-fopenmp') .or. has(arguments, '-frecursive'))) cycle
      if (index(','//list//',', ',all,') > 0 .or. index(','//list//',', ','//trim(names(i))//',') > 0) &
        call add_kinds('checks('//trim(names(i))//')')
    end do
  end subroutine add_checks

  subroutine show_preprocessed()
    character(len=:), allocatable :: content
    integer :: i
    do i = 1, size(inputs)
      call preprocess(inputs(i)%s, options, content)
      if (output /= '' .and. output /= '-') then
        call write_file(output, content)
      else
        call write_file('/dev/stdout', content)
      end if
    end do
  end subroutine show_preprocessed

  ! ------ One file

  function tool(name) result(command)
    character(len=*), intent(in) :: name
    type(text), allocatable :: command(:)
    allocate (command(1))
    command(1)%s = home//'/'//compiler//name
  end function tool

  function own_library(source) result(parts)         ! the interfaces of the library that a file seems to need
    character(len=*), intent(in) :: source
    character(len=:), allocatable :: parts, library
    logical :: is_there
    parts = ''
    call read_file(home//'/library.parts', library, is_there)
    if (is_there) parts = choose_library(library, source, .false.)
  end function own_library

  subroutine describe(source, facts, interfaces)     ! facts: a line for each unit and use statement
    character(len=*), intent(in) :: source
    character(len=:), allocatable, intent(out) :: facts, interfaces
    character(len=:), allocatable :: content
    integer :: status, at
    logical :: is_there
    call write_file(options%work//'/source', source)
    call start(tool('describe_file'), status, input=options%work//'/source', output=options%work//'/facts', &
               messages=options%work//'/message')
    if (status /= 0) then
      call write_file(options%work//'/source', source//own_library(source))
      call stop_with_mistakes(options%work//'/source')
    end if
    call read_file(options%work//'/facts', content, is_there)
    at = index(end_of_line//content, end_of_line//'interface ')
    if (at == 0) at = len(content) + 1
    facts = content(:at - 1)
    interfaces = content(at:)
  end subroutine describe

  subroutine compile(name)
    character(len=*), intent(in) :: name
    character(len=:), allocatable :: source, facts, object
    if (.not. is_fortran_name(name)) then
      call compile_with_c(name, output)
      return
    end if
    call translate(name, source, facts)
    if (only_check) return
    object = output
    if (object == '') object = without_ending(base_of(name))//'.o'
    call write_machine_code(object, record(name, facts, source))
  end subroutine compile

  subroutine write_machine_code(object, content)     ! of the file that was checked last. content: its source
    character(len=*), intent(in) :: object, content
    character(len=:), allocatable :: code, bytes, mistake
    logical :: is_there
    call read_file(options%work//'/checked', code, is_there)
    if (.not. is_there) code = ''                    ! a file without statements
    call assemble(code, content, bytes, mistake)
    if (mistake /= '') call stop_with(mistake)
    call write_file(object, bytes)
  end subroutine write_machine_code

  function has_statements(source) result(answer)     ! not only comments
    character(len=*), intent(in) :: source
    logical :: answer
    character(len=:), allocatable :: line
    logical :: is_fixed
    integer :: at, first, last
    answer = .true.
    at = 1
    call next_line(source, at, first, last)
    is_fixed = index(source(first:last), 'form(fixed)') > 0
    do while (at > 0)
      call next_line(source, at, first, last)
      line = trim(adjustl(source(first:last)))//' '
      if (line == ' ' .or. line(1:1) == '!' .or. line(1:1) == '#') cycle
      if (is_fixed .and. scan(source(first:first), 'cC*') > 0) cycle
      return
    end do
    answer = .false.
  end function has_statements

  function record(name, facts, source) result(r)
    character(len=*), intent(in) :: name, facts, source
    character(len=:), allocatable :: r
    r = number_text(len(facts))//' '//number_text(len(source))//' '//name//end_of_line//facts//source
  end function record

  function without_ending(name) result(s)
    character(len=*), intent(in) :: name
    character(len=:), allocatable :: s
    integer :: at
    at = index(name, '.', back=.true.)
    if (at < 2) at = len(name) + 1
    s = name(:at - 1)
  end function without_ending

  subroutine compile_with_c(name, object)            ! object can be empty
    character(len=*), intent(in) :: name, object
    type(text), allocatable :: command(:)
    integer :: i, status
    call append(command, 'cc')
    call append(command, '-c')
    do i = 1, size(arguments)
      if (index(arguments(i)%s, '-std=c') == 1 .or. index(arguments(i)%s, '-std=gnu') == 1 .and. len(arguments(i)%s) > 8) &
        call append(command, arguments(i)%s)
      if (index(arguments(i)%s, '-I') == 1 .or. index(arguments(i)%s, '-D') == 1 .or. index(arguments(i)%s, '-O') == 1 .or. &
          arguments(i)%s == '-fPIC' .or. arguments(i)%s == '-fopenmp' .and. machine /= 'aarch64-macos') call append(command, &
            arguments(i)%s)
    end do
    call append(command, '-idirafter')               ! ISO_Fortran_binding.h, if the C compiler has none
    call append(command, home//'/include')
    if (object /= '') call append(command, '-o')
    if (object /= '') call append(command, object)
    call append(command, name)
    call start(command, status)
    if (status /= 0) stop 1, quiet=.true.
  end subroutine compile_with_c

  ! Translates a file and writes the interfaces of its modules
  subroutine translate(name, source, facts)
    character(len=*), intent(in) :: name
    character(len=:), allocatable, intent(out) :: source, facts
    character(len=:), allocatable :: interfaces, used
    type(text), allocatable :: known(:)
    if (.not. file_exists(name)) call stop_with(name//': no such file')
    call read_source(name, options, source)
    facts = ''
    if (.not. has_statements(source)) return         ! some generators write such files
    call describe(source, facts, interfaces)
    allocate (known(0))
    used = ''
    call add_used(name, facts, facts, known, used)
    call translate_text(used//source)
    call write_interfaces(facts, interfaces, source)
  end subroutine translate

  subroutine translate_text(source)                  ! with the interfaces of the modules that it uses
    character(len=*), intent(in) :: source
    character(len=:), allocatable :: library
    logical :: is_there
    integer :: status, attempt
    call read_file(home//'/library.parts', library, is_there)
    if (.not. is_there) call stop_with(home//' has no library.parts')
    do attempt = 1, 2                                ! at first with the modules of the library that the file seems to use
      call write_file(options%work//'/checked_file', with_word(source, 'output(object)')// &
                      choose_library(library, source, attempt == 2))
      call start(tool('fortran_to_a2'), status, input=options%work//'/checked_file', output=options%work//'/checked', &
                 messages=options%work//'/message')
      if (status == 0) return
    end do
    call stop_with_mistakes(options%work//'/checked_file')
  end subroutine translate_text

  ! input: what fortran_to_a2 could read, or empty
  subroutine stop_with_mistakes(input)
    character(len=*), intent(in) :: input
    character(len=:), allocatable :: found, message, first
    integer :: ignored_status
    logical :: is_there
    message = options%work//'/message'
    call run("LC_ALL=C sed '/^STOP 1$/d' "//quoted(message)//' > '//quoted(message//'s'), ignored_status)
    call read_file(message//'s', first, is_there)
    if (.not. is_there) first = ''
    first = first(:index(first//end_of_line, end_of_line) - 1)
    found = ''
    if (input /= '') call list_mistakes(tool('fortran_to_a2'), input, options%work, first, found)
    if (found == '') then                            ! in the same form
      call run("LC_ALL=C sed -e 's/^\([^:]*:[0-9]*:[0-9]*: \)/\1error: /' "// &
               "-e 's/^x_[a-z_0-9]*$/ffc: error: the runtime library has no &/' "//quoted(message//'s')//' > '// &
               quoted(message), ignored_status)
      call read_file(message, found, is_there)
      if (.not. is_there) found = ''
      if (found == '') found = 'ffc: error: fortran_to_a2 ended without a message'//end_of_line
    end if
    write (error_unit, '(a)', advance='no') found
    stop 1, quiet=.true.
  end subroutine stop_with_mistakes

  ! ffc a.f90 b.f90, in the form that fortcheck expects. Tools that build in steps check in their own way, if at all
  function has_only_sources() result(answer)
    logical :: answer
    integer :: i
    answer = .false.
    if (options%is_fixed .or. options%is_free .or. options%is_preprocessed .or. options%is_not_preprocessed) return
    if (allocated(options%kinds)) then               ! fortcheck counts with the usual ones
      if (index(options%kinds, ' integers(') > 0 .or. index(options%kinds, ' reals(') > 0 .or. &
          index(options%kinds, ' kind') > 0 .or. index(options%kinds, ' overflow(') > 0) return
    end if
    do i = 1, size(for_linker)
      if (for_linker(i)%s(1:1) == '-') cycle
      answer = is_fortran_name(for_linker(i)%s)
      if (.not. answer) return
    end do
  end function has_only_sources

  ! What is wrong each time, and how many places are not proven to be right: rules of Safe Fortran, see the README of fortcheck
  subroutine check_sources()
    character(len=:), allocatable :: files, found
    integer :: i, ignored_status                     ! mistakes were found
    logical :: is_there
    files = '--strict'
    do i = 1, size(folders)
      files = files//' -I '//quoted(folders(i)%s)
    end do
    do i = 1, size(options%defines)
      if (options%defines(i)%s(1:2) == '-D') files = files//' -D '//quoted(options%defines(i)%s(3:))
    end do
    do i = 1, size(for_linker)
      if (for_linker(i)%s(1:1) /= '-') files = files//' '//quoted(for_linker(i)%s)
    end do
    call run('p='//quoted(home//'/fortcheck')//'; [ -x "$p" ] && "$p" '//files//' 2> /dev/null | awk '// &
             merge('-v all=1 ', '         ', lists_unproven)//"'"// &
             '/^[^ ].*:[0-9]+: (error|advice): /{keep = /: error: /; '// &
             'if (/\[(leak|data-race|dangling-pointer|never-set)\]$/) keep = 1; '// &
             'if (/\[aliasing\]$/ && !/: perhaps /) keep = 1; '// &
             'if (!keep && /\[(not-proven|unsafe|missing-case|aliasing)\]$/) {n++; keep = all} '// &
             'sub(/: (error|advice): /, ": warning: ")} keep{print} '// &
             'END{if (n && !all) print "ffc: " n " place(s) not proven to be right, -Wstrict lists them"}'// &
             "' > "//quoted(options%work//'/warnings'), ignored_status)
    call read_file(options%work//'/warnings', found, is_there)
    if (.not. is_there) return
    write (error_unit, '(a)', advance='no') found
    if (are_errors .and. index(found, ': warning: ') > 0) call stop_with('warnings are errors because of -Werror')
  end subroutine check_sources

  function checker(name) result(command)             ! fortcheck of ffc or another one, for this file
    character(len=*), intent(in) :: name
    character(len=:), allocatable :: command
    command = '{ p='//quoted(home//'/fortcheck')//'; [ -x "$p" ] || p=$(command -v fortcheck) && "$p" '//quoted(name)//'; }'
  end function checker

  ! The interfaces of all modules that a file uses, those that others need first
  recursive subroutine add_used(name, facts, own, known, used)
    character(len=*), intent(in) :: name, facts, own ! own: facts of the file itself, whose modules are not read
    type(text), allocatable, intent(inout) :: known(:)
    character(len=:), allocatable, intent(inout) :: used
    character(len=:), allocatable :: line, unit
    integer :: at, first, last, space
    at = 1
    if (len(facts) == 0) return
    do while (at > 0)
      call next_line(facts, at, first, last)
      line = facts(first:last)
      if (index(line, 'use ') == 1) call add_module(name, line(5:), '.mod', own, known, used)
      if (index(line, 'folder ') == 1) call note(noted_folders, line(8:))
      if (index(line, 'submodule ') == 1) then
        unit = line(11:)
        space = index(unit, ' ')
        line = unit(space + 1:)
        line = line(:index(line, ' ') - 1)           ! the parent
        if (index(end_of_line//own, end_of_line//'module '//unit(:space - 1)//end_of_line) > 0) cycle
        if (line == unit(:space - 1)) then
          call add_module(name, line, '.smod', '', known, used)
        else
          call add_module(name, unit(:space - 1)//'@'//line, '.smod', '', known, used)
        end if
      end if
    end do
  end subroutine add_used

  ! The first line that begins with use or submodule and has the name. 1 if it comes from an included file
  function line_of_use(name, module_name) result(number)
    character(len=*), intent(in) :: name, module_name
    character(len=:), allocatable :: content, line
    integer :: number, at, first, last, i
    logical :: is_there
    call read_file(name, content, is_there)
    number = 0
    at = 1
    do while (is_there .and. at > 0)
      call next_line(content, at, first, last)
      number = number + 1
      line = adjustl(lower(content(first:last)))//' '
      if (index(line, 'use') /= 1 .and. index(line, 'submodule') /= 1) cycle
      i = index(line, module_name)
      if (i < 4) cycle
      if (verify(line(i - 1:i - 1), ' :(') == 0 .and. verify(line(i + len(module_name):i + len(module_name)), ' ,!:)') == 0) return
    end do
    number = 1
  end function line_of_use

  recursive subroutine add_module(name, module_name, ending, own, known, used)
    character(len=*), intent(in) :: name, module_name, ending, own
    type(text), allocatable, intent(inout) :: known(:)
    character(len=:), allocatable, intent(inout) :: used
    character(len=:), allocatable :: content, path
    integer :: i, bytes, start
    logical :: is_there
    if (has(known, module_name)) return
    if (index(end_of_line//own, end_of_line//'module '//module_name//end_of_line) > 0) return
    is_there = .false.
    path = module_name//ending
    if (allocated(options%includes)) then
      do i = 1, size(options%includes)
        path = options%includes(i)%s//'/'//module_name//ending
        call read_file(path, content, is_there)
        if (is_there) exit
      end do
    end if
    if (.not. is_there) then
      path = module_name//ending
      call read_file(path, content, is_there)
    end if
    if (.not. is_there) then
      do i = 1, size(noted_folders)
        path = noted_folders(i)%s//module_name//ending
        call read_file(path, content, is_there)
        if (is_there) exit
      end do
      if (.not. is_there) path = module_name//ending
    end if
    if (is_there) call note(used_folders, full_path(folder_of(path)))
    if (is_there) is_there = index(content, 'ffc ') == 1
    if (.not. is_there) then                         ! of a library that ffc has compiled beside the one of another compiler
      if (allocated(content)) deallocate (content)
      call read_file(modules//'/'//module_name//ending, content, is_there)
      if (is_there) path = modules//'/'//module_name//ending
    end if
    if (.not. is_there) then
      if (any(own_modules == module_name)) return
      if (file_exists(path)) call stop_with(path//' was not written by ffc and '//modules//' has no other one')
      call stop_at(name, line_of_use(name, module_name), 'cannot open the module file '//module_name//ending// &
                   ' of the module '//module_name)
    end if
    read (content(5:), *) bytes                      ! ffc BYTES, then the facts, then the text
    start = index(content, end_of_line) + 1
    call note_modules(content(start:start + bytes - 1), known)
    call add_used(path, content(start:start + bytes - 1), content(start:start + bytes - 1), known, used)
    used = used//with_word(content(start + bytes:), 'modules(elsewhere)')
  end subroutine add_module

  function with_word(content, word) result(marked)   ! in the first line, which names the language
    character(len=*), intent(in) :: content, word
    character(len=:), allocatable :: marked
    character(len=*), parameter :: start = '!$fo language('
    integer :: at
    at = index(content(:min(len(content), 40)), ')')
    if (index(content, start) == 1 .and. at > 0) then
      marked = content(:at)//' '//word//content(at + 1:)
    else
      marked = start//'gnu) '//word//end_of_line//content
    end if
  end function with_word

  subroutine note(list, s)
    type(text), allocatable, intent(inout) :: list(:)
    character(len=*), intent(in) :: s
    if (.not. has(list, s)) call append(list, s)
  end subroutine note

  function full_path(folder) result(path)
    character(len=*), intent(in) :: folder
    character(len=:), allocatable :: path
    if (index(folder, '/') == 1) then
      path = folder
    else
      call read_environment('PWD', path)
      path = path//'/'//folder
    end if
  end function full_path

  function folder_lines() result(lines)
    character(len=:), allocatable :: lines
    integer :: i
    lines = ''
    do i = 1, size(used_folders)
      lines = lines//'folder '//used_folders(i)%s//end_of_line
    end do
  end function folder_lines

  subroutine note_modules(facts, known)              ! that a file has
    character(len=*), intent(in) :: facts
    type(text), allocatable, intent(inout) :: known(:)
    integer :: at, first, last
    at = 1
    if (len(facts) == 0) return
    do while (at > 0)
      call next_line(facts, at, first, last)
      if (index(facts(first:last), 'module ') == 1) call append(known, facts(first + 7:last))
    end do
  end subroutine note_modules

  subroutine write_interfaces(facts, interfaces, source)
    character(len=*), intent(in) :: facts, interfaces, source
    character(len=:), allocatable :: line, name, header, own_facts, all_facts, folder, ancestor
    integer :: at, first, last, start, next, ending, space
    folder = ''
    all_facts = folder_lines()//facts
    if (module_folder /= '') folder = module_folder//'/'
    at = 1
    call next_line(source, at, first, last)
    header = '!$fo language(gnu) links(c)'
    if (allocated(options%language)) then            ! templates stay in the interface
      if (options%language == 'lfortran') header = '!$fo language(lfortran) links(c)'
    end if
    header = header//directives_of(options)
    header = header//end_of_line
    start = 1
    do while (start <= len(interfaces))              ! interface NAME, then its text
      at = start
      call next_line(interfaces, at, first, last)
      name = interfaces(first + 10:last)
      next = index(interfaces(last + 1:), end_of_line//'end module '//name//end_of_line)
      if (next == 0) call stop_with('the interface of '//name//' has no end')
      ending = last + next + len('end module ') + len(name) + 1
      own_facts = 'module '//name//end_of_line
      own_facts = folder_lines()//own_facts
      call add_uses(interfaces(last + 2:ending), own_facts)
      call replace_file(folder//name//'.mod', 'ffc '//number_text(len(own_facts))//end_of_line//own_facts//header// &
                        interfaces(last + 2:ending))
      call replace_file(folder//name//'.smod', 'ffc '//number_text(len(all_facts))//end_of_line//all_facts//source)
      start = ending + 1
    end do
    at = 1
    do while (at > 0 .and. len(facts) > 0)
      call next_line(facts, at, first, last)
      line = facts(first:last)
      if (index(line, 'submodule ') /= 1) cycle
      line = line(11:)
      space = index(line, ' ')
      ancestor = line(:space - 1)
      name = line(index(line, ' ', back=.true.) + 1:)
      call replace_file(folder//ancestor//'@'//name//'.smod', 'ffc '//number_text(len(all_facts))//end_of_line//all_facts//source)
    end do
  end subroutine write_interfaces

  subroutine add_uses(interface_text, facts)
    character(len=*), intent(in) :: interface_text
    character(len=:), allocatable, intent(inout) :: facts
    character(len=:), allocatable :: line
    integer :: at, first, last
    at = 1
    do while (at > 0)
      call next_line(interface_text, at, first, last)
      line = interface_text(first:last)
      if (index(line, 'use ') /= 1 .and. index(line, 'use,') /= 1 .and. index(line, 'use::') /= 1) cycle
      if (index(line, 'intrinsic ::') > 0 .and. index(line, 'non_intrinsic') == 0) cycle
      if (index(line, '::') > 0 .and. (line(4:4) == ',' .or. line(4:4) == ':' .or. line(5:5) == ':')) then
        line = adjustl(line(index(line, '::') + 2:))
      else
        line = adjustl(line(5:))
      end if
      last = scan(line, ', ;')
      if (last == 0) last = len(line) + 1
      if (index(facts, end_of_line//'use '//line(:last - 1)//end_of_line) == 0) &
        facts = facts//'use '//line(:last - 1)//end_of_line
    end do
  end subroutine add_uses

  subroutine replace_file(name, content)             ! an equal file keeps its time, so that its users are not compiled again
    character(len=*), intent(in) :: name, content
    character(len=:), allocatable :: before
    logical :: is_there
    call read_file(name, before, is_there)
    if (is_there) then
      if (len(before) == len(content)) then
        if (before == content) return
      end if
    end if
    call write_file(name, content)
  end subroutine replace_file

  ! ------ The program

  function is_source_of_c(name) result(answer)
    character(len=*), intent(in) :: name
    logical :: answer
    select case (ending_of(name))
    case ('c', 'cc', 'cpp', 'cxx', 'C', 's', 'S')
      answer = .true.
    case default
      answer = .false.
    end select
  end function is_source_of_c

  subroutine link()
    character(len=:), allocatable :: name, source, facts, object
    type(text), allocatable :: command(:)
    integer :: i, status
    if (output == '') output = 'a.out'
    if (system_target == 'fortos') then
      call link_fortos()
      return
    end if
    call append(command, linker)
    call append(command, '-o')
    call append(command, output)
    if (file_exists(modules//'/library.a')) call append(command, '-Wl,--copy-dt-needed-entries')     ! the C libraries below it
    do i = 1, size(for_linker)
      name = for_linker(i)%s
      if (name(1:1) /= '-') then
        object = options%work//'/'//without_ending(base_of(name))//number_text(i)//'.o'
        if (is_fortran_name(name)) then
          call translate(name, source, facts)
          call write_machine_code(object, record(name, facts, source))
          name = object
        else if (is_source_of_c(name)) then
          call compile_with_c(name, object)
          name = object
        end if
      end if
      call append(command, name)
    end do
    if (has_only_sources() .and. .not. is_silent) then
      call check_sources()
    else if (has_warnings) then
      call warn()
    end if
    if (file_exists(modules//'/library.a')) call append(command, modules//'/library.a')
    call append(command, home//'/libffc.a')
    if (machine /= 'aarch64-macos') call append(command, '-Wl,--as-needed,-lm,--no-as-needed')            ! for interfaces of C
    if (machine == 'aarch64-macos' .and. options%has_openmp .and. file_exists(gomp_of_macos)) call append(command, gomp_of_macos)
    call start(command, status)
    do i = 1, size(command)
      if (index(command(i)%s, options%work) == 1) call remove_file(command(i)%s)
    end do
    if (status /= 0) stop 1, quiet=.true.
  end subroutine link

  ! Flat A2 binary for FortOS `run`, using FortOS system calls and start code
  subroutine link_fortos()
    character(len=:), allocatable :: name, source, facts, interfaces, program_source, library, start_code, a2_text
    type(text), allocatable :: found(:), command(:)
    logical :: is_archive, is_there
    integer :: i, status
    do i = 1, size(for_linker)
      name = for_linker(i)%s
      if (name(1:1) == '-') cycle
      if (is_fortran_name(name)) then
        if (.not. file_exists(name)) call stop_with(name//': no such file')
        call read_source(name, options, source)
        if (.not. has_statements(source)) cycle
        call describe(source, facts, interfaces)
        call add_unit(name, facts, source, .true.)
      else
        call sources_in(name, found, is_archive)
        call add_units(found, .not. is_archive)
      end if
    end do
    call write_program(options%work//'/fortos_program.f90')
    call read_file(options%work//'/fortos_program.f90', program_source, is_there)
    if (.not. is_there) call stop_with('no Fortran sources for --system fortos')
    call read_file(home//'/library_fortos.x86_64', library, is_there)
    if (.not. is_there) call stop_with(home//' has no library_fortos.x86_64')
    call strip_links_c(program_source)
    call write_file(options%work//'/fortos_in', program_source//library)
    call start(tool('fortran_to_a2'), status, input=options%work//'/fortos_in', output=options%work//'/fortos.a2', &
               messages=options%work//'/message')
    if (status /= 0) call stop_with_mistakes(options%work//'/fortos_in')
    call read_file(home//'/fortos_start.a2', start_code, is_there)
    if (.not. is_there) call stop_with(home//' has no fortos_start.a2')
    call read_file(options%work//'/fortos.a2', a2_text, is_there)
    call write_file(options%work//'/fortos_full.a2', start_code//a2_text)
    call append(command, home//'/starter')
    call append(command, home//'/a2')
    call start(command, status, input=options%work//'/fortos_full.a2', output=output, messages=options%work//'/message')
    if (status /= 0) then
      call read_file(options%work//'/message', a2_text, is_there)
      if (is_there .and. len(a2_text) > 0) write (error_unit, '(a)') a2_text
      call stop_with('a2 failed for --system fortos')
    end if
  end subroutine link_fortos

  subroutine strip_links_c(s)
    character(len=:), allocatable, intent(inout) :: s
    integer :: at
    do
      at = index(s, ' links(c)')
      if (at == 0) exit
      s = s(:at - 1)//s(at + 9:)
    end do
  end subroutine strip_links_c

  ! Mistakes that show in the whole program only, such as a value that another procedure has to give first
  subroutine warn()
    character(len=:), allocatable :: found, name
    type(text), allocatable :: sources(:)
    logical :: is_archive
    integer :: i, ignored_status                     ! mistakes were found
    logical :: is_there
    do i = 1, size(for_linker)
      name = for_linker(i)%s
      if (index(name, '-l') == 1) then
        call find_library(name(3:), sources)
        call add_units(sources, .false.)
      else if (name(1:1) /= '-') then
        if (is_fortran_name(name) .or. is_source_of_c(name)) &
          name = options%work//'/'//without_ending(base_of(name))//number_text(i)//'.o'
        call sources_in(name, sources, is_archive)
        call add_units(sources, .not. is_archive)
      end if
    end do
    name = options%work//'/program.f90'
    call write_program(name)
    ! ffc has read the program, so what fortcheck cannot read needs an option that it does not know
    call run(checker(name)//" 2> /dev/null | LC_ALL=C sed -n '/: error: unexpected (/d; /: error: /{s//: warning: /;N;N;p;}' > "// &
             quoted(options%work//'/warnings'), ignored_status)
    call read_file(options%work//'/warnings', found, is_there)
    if (.not. is_there) return
    if (len(found) == 0) return
    write (error_unit, '(a)', advance='no') found
    if (are_errors) call stop_with('warnings are errors because of -Werror')
  end subroutine warn

  subroutine find_library(name, found)               ! the first one in the folders of -L
    character(len=*), intent(in) :: name
    type(text), allocatable, intent(out) :: found(:)
    character(len=:), allocatable :: file
    logical :: is_archive
    integer :: i
    allocate (found(0))
    do i = 1, size(library_folders)
      file = library_folders(i)%s//'/lib'//name//'.so'
      if (.not. file_exists(file)) file = library_folders(i)%s//'/lib'//name//'.a'
      if (.not. file_exists(file)) cycle
      call sources_in(file, found, is_archive)
      return
    end do
  end subroutine find_library

end program ffc
